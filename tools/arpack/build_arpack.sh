#!/usr/bin/env bash
# 把 ARPACK-NG 编译成**自包含**的 macOS 动态库，随仓库分发。
#
# ## 为什么自己编
#
# 1. **系统 Accelerate 不含 ARPACK**：实测 `nm` 在
#    /System/Library/Frameworks/Accelerate.framework 里查 `_dnaupd/_dsaupd/_dneupd/_dseupd`
#    的结果是 **0 个符号**（Apple 只提供了 LAPACK 的一部分）。
# 2. **不依赖 Homebrew**：brew 的 arpack 会拉 gcc + open-mpi，体积数百 MB，
#    且用户的 Homebrew 路径不确定。
# 3. **避免重复编译**：Rust 侧只做动态链接（`-l dylib=arpack`），
#    编译时间不受影响；用户也不需要为 ARPACK 单独装 Fortran 编译器。
#
# ## 产物（3 个文件，共 ~7.4 MB）
#
#   libarpack_bundle.dylib   ARPACK 本体
#   libgfortran.5.dylib      Fortran 运行时（ARPACK 是 Fortran 写的）
#   libquadmath.0.dylib      quad precision（gfortran 依赖）
#
# 三者的依赖都用 `install_name_tool` 改成了 `@loader_path/`，因此**可整体搬移**。
# 唯一的外部依赖是系统自带的 Accelerate 与 libSystem。
#
# ## 实测要点（踩过的坑）
#
# · `-DBLAS_LIBRARIES="-framework Accelerate"` 能去掉 openblas 依赖
# · 必须 `BUILD_SHARED_LIBS=OFF` 先出静态库，再用 gfortran 链接成 dylib；
#   直接让 CMake 出 shared 库时，gfortran 运行时**不会**被静态编入
# · 用 clang 链接会因 `__float128` 缺少运行时而失败 ⇒ **必须用 gfortran 链接**
# · 改完 install_name **必须 ad-hoc 重签名**（`codesign --force --sign -`），
#   否则 dlopen 会直接 kill 进程（实测："Killed: 9"）
#
# ## 用法
#
#   ./build_arpack.sh              # 编译到 ./dist
#   ARPACK_VER=3.9.1 ./build_arpack.sh
#
# 需要：cmake、gfortran（Homebrew 的 gcc 自带）、Xcode CLT。

set -euo pipefail

VER="${ARPACK_VER:-3.9.1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$HERE/build"
DIST="$HERE/dist"
SRC_URL="https://github.com/opencollab/arpack-ng/archive/refs/tags/${VER}.tar.gz"

GF="$(dirname "$(gfortran -print-file-name=libgfortran.a)")"
[ -f "$GF/libgfortran.a" ] || { echo "找不到 libgfortran.a，请先装 gfortran"; exit 1; }

echo "==> ARPACK-NG $VER"
echo "    gfortran 运行时: $GF"

rm -rf "$WORK" "$DIST"
mkdir -p "$WORK" "$DIST"

# ── 1. 取源码 ────────────────────────────────────────────────
if [ ! -f "$WORK/arpack.tar.gz" ]; then
  echo "==> 下载源码"
  curl -sL --max-time 180 -o "$WORK/arpack.tar.gz" "$SRC_URL"
fi
tar xzf "$WORK/arpack.tar.gz" -C "$WORK"
SRCDIR="$WORK/arpack-ng-$VER"
[ -d "$SRCDIR" ] || { echo "解包失败：找不到 $SRCDIR"; exit 1; }

# ── 2. 编静态库（关键：先静态，再用 gfortran 链接成 dylib）────
echo "==> 编译静态库"
mkdir -p "$SRCDIR/build-static"
cd "$SRCDIR/build-static"
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DEXAMPLES=OFF -DTESTS=OFF -DICB=OFF -DMPI=OFF -DINTERFACE64=OFF \
  -DBLAS_LIBRARIES="-framework Accelerate" \
  -DLAPACK_LIBRARIES="-framework Accelerate" \
  > cmake.log 2>&1
cmake --build . -j"$(sysctl -n hw.ncpu)" > build.log 2>&1

LIBARPACK="$(find "$SRCDIR/build-static" -name 'libarpack.a' | head -1)"
[ -f "$LIBARPACK" ] || { echo "没编出 libarpack.a"; tail -20 build.log; exit 1; }
echo "    $(ls -lh "$LIBARPACK" | awk '{print $5}')"

# ── 3. 链成自包含 dylib（必须用 gfortran，clang 缺 __float128 运行时）
echo "==> 链接 libarpack_bundle.dylib"
cd "$DIST"
gfortran -dynamiclib -o libarpack_bundle.dylib \
  -Wl,-all_load "$LIBARPACK" \
  -Wl,-force_load,"$GF/libgfortran.a" \
  -Wl,-force_load,"$GF/libquadmath.a" \
  -framework Accelerate \
  -Wl,-dead_strip \
  -install_name @rpath/libarpack_bundle.dylib

# ── 4. 带上 Fortran 运行时的 dylib（gfortran 会以动态方式引用它们）──
echo "==> 收集 Fortran 运行时"
cp "$GF/libgfortran.5.dylib" "$GF/libquadmath.0.dylib" .

# ── 5. 全部改成 @loader_path，实现可搬移 ─────────────────────
echo "==> 改 install_name 为 @loader_path"
# ⚠️ 必须先 sleep 再改：刚 cp 完的文件句柄未释放时，install_name_tool 会静默失败
#    （实测：第一条 -change 无效，otool -L 仍是绝对路径 ⇒ 换台机器就找不到库）
sleep 1
install_name_tool -id @rpath/libarpack_bundle.dylib libarpack_bundle.dylib 2>/dev/null || true

# ⚠️ 关键：不能拿 `gfortran -print-file-name` 的路径去 -change。
#    它返回带 `..` 的形式（/opt/homebrew/Cellar/gcc/x/bin/../lib/gcc/current/...），
#    而 dylib 里记录的是符号链接解析后的 /opt/homebrew/opt/gcc/lib/gcc/current/...
#    两者字面不同 ⇒ -change 静默失效。必须从 `otool -L` 读出实际记录的路径。
for dep in libgfortran.5.dylib libquadmath.0.dylib; do
  recorded="$(otool -L libarpack_bundle.dylib | awk '{print $1}' | grep "/$dep\$" | head -1)"
  if [ -z "$recorded" ]; then
    echo "  ⚠️  未见 $dep 的依赖记录（可能已被静态化）"
    continue
  fi
  for attempt in 1 2 3; do
    install_name_tool -change "$recorded" "@loader_path/$dep" libarpack_bundle.dylib 2>/dev/null || true
    otool -L libarpack_bundle.dylib | grep -q "@loader_path/$dep" && break
    sleep 1
  done
  echo "  $dep: $recorded → @loader_path/$dep"
done
install_name_tool -id @loader_path/libgfortran.5.dylib libgfortran.5.dylib 2>/dev/null || true
install_name_tool -id @loader_path/libquadmath.0.dylib libquadmath.0.dylib 2>/dev/null || true

# 断言：不允许残留 /opt/homebrew 的绝对路径
if otool -L libarpack_bundle.dylib | grep -q "/opt/homebrew"; then
  echo "  ❌ 仍有 /opt/homebrew 绝对路径依赖（换机器会挂）"
  otool -L libarpack_bundle.dylib | grep "/opt/homebrew" | sed 's/^/     /'
  exit 1
fi
echo "  ✅ 依赖已全部改为 @loader_path（可搬移）"

# ── 6. ad-hoc 重签名（不签会让 dlopen 直接 Killed: 9）────────
echo "==> ad-hoc 签名"
for f in libarpack_bundle.dylib libgfortran.5.dylib libquadmath.0.dylib; do
  codesign --force --sign - "$f" 2>/dev/null || echo "  警告：$f 签名失败"
done

# ── 7. 自检 ─────────────────────────────────────────────────
echo "==> 自检"
FAIL=0
for s in _dnaupd_ _dneupd_ _dsaupd_ _dseupd_; do
  if nm -gU libarpack_bundle.dylib 2>/dev/null | grep -q " $s\$"; then
    echo "  ✅ $s"
  else
    echo "  ❌ $s 缺失"; FAIL=1
  fi
done

echo "==> 依赖"
otool -L libarpack_bundle.dylib | sed -n '2,$p' | sed 's/^/    /'

echo "==> 通过 ctypes 实际加载"
if python3 - <<'PY'
import ctypes, sys
try:
    lib = ctypes.CDLL(__import__("os").path.join(__import__("os").path.dirname(__file__) or ".", "libarpack_bundle.dylib"))
except Exception:
    import os
    lib = ctypes.CDLL(os.path.abspath("libarpack_bundle.dylib"))
for s in ("dnaupd_", "dneupd_", "dsaupd_", "dseupd_"):
    if not getattr(lib, s, None):
        sys.exit(1)
print("    dlopen OK")
PY
then :; else echo "  ❌ dlopen 失败"; FAIL=1; fi

echo "==> 产物"
du -ch libarpack_bundle.dylib libgfortran.5.dylib libquadmath.0.dylib | tail -1 | sed 's/^/    /'

if [ "$FAIL" -ne 0 ]; then echo "❌ 构建未通过自检"; exit 1; fi
echo "✅ 完成：$DIST"
