#!/bin/bash
# Rebuild libActsPluginEDM4hep.so of the base image's ACTS (spack acts@44.99.99-colliderml-arrow, commit 5c4c1b58)
# with acts_edm4hep_covariance_order.patch. Runs inside the base image (builder stage of ../Containerfile).
#
# The compile and link commands are the ones the image's own ACTS build ran, read from its spack build log
# ($P/.spack/spack-build-out.txt.gz), with the spack build environment ($P/.spack/spack-build-env.txt) and the
# spack compiler wrapper 1.1.0 at the path that build used. The source and build trees are recreated at the original
# stage paths; the podio-generated headers and ActsVersion.hpp are the installed copies. Without the patch this gives
# a file byte-identical to the image's libActsPluginEDM4hep.so (sha256 e18875ae...).
#
#   build_plugin.sh ACTS_SRC_TGZ COMPILER_WRAPPER_TGZ OUTDIR [PATCH]
set -euo pipefail
SRC_TGZ=$1; CW_TGZ=$2; OUT=$3; PATCH=${4:-}
H=lnywcfu62aua4tljvjsnhvlqfdard7od
P=/spack/opt/spack/linux-x86_64/acts-44.99.99-colliderml-arrow-$H
STAGE=/tmp/root/spack-stage/spack-stage-acts-44.99.99-colliderml-arrow-$H
B=$STAGE/spack-build-lnywcfu
CW=/spack/opt/spack/linux-x86_64/compiler-wrapper-1.1.0-m2hzi6ouuda4xfn6tiiaok5ekmsr62nh/libexec/spack
ORIG_SHA256=e18875ae1ca03c1fa276da1d93703e30bf47de0cf0d40628f80636372c5052ba

echo "a07b35081d14b0729090bc1e5790a5dda2d5b997e064c62da39a1224ee249b2a  $CW_TGZ" | sha256sum --check --strict
echo "f62ce1d9e2057673dbeeb93cfc6bac1bf3baf8fe9030d1b9b2c30c98413a0cdb  $SRC_TGZ" | sha256sum --check --strict
echo "$ORIG_SHA256  $P/lib/libActsPluginEDM4hep.so" | sha256sum --check --strict

# spack compiler wrapper (cc.sh of compiler-wrapper 1.1.0; spack's add_lfortran.patch only touches Fortran)
work=$(mktemp -d)
tar xzf "$CW_TGZ" -C "$work"
mkdir -p $CW/gcc
install -m 0755 "$work/compiler-wrapper-1.1.0/cc.sh" $CW/cc
ln -sf $CW/cc $CW/gcc/g++

# source and build trees at the original paths
rm -rf $STAGE; mkdir -p $STAGE
tar xzf "$SRC_TGZ" -C $STAGE
mv $STAGE/acts-5c4c1b583ed6e7bf6f7e734a2001fde673ae8b48 $STAGE/spack-src
if [ -n "$PATCH" ]; then (cd $STAGE/spack-src && patch -p1 < "$PATCH"); fi
mkdir -p $B/Plugins/EDM4hep/CMakeFiles/ActsPluginEDM4hep.dir/src $B/Plugins/EDM4hep/generated $B/Core/include/Acts $B/lib
cp -a $P/include/ActsPodioEdm $B/Plugins/EDM4hep/generated/
cp -a $P/include/Acts/ActsVersion.hpp $B/Core/include/Acts/
ln -sf $P/lib/libActsCore.so $B/lib/libActsCore.so
ln -sf $P/lib/libActsPodioEdm.so $B/lib/libActsPodioEdm.so

# the three commands of the original build: two compiles and the link
zcat $P/.spack/spack-build-out.txt.gz > "$work/build-out.txt"
cmds=$(grep -E -- "-c $STAGE/spack-src/Plugins/EDM4hep/src/(EDM4hepUtil|PodioUtil)\.cpp$" "$work/build-out.txt" | sed 's/^cd [^&]*&& //'
       grep -E -- "-o \.\./\.\./lib/libActsPluginEDM4hep\.so " "$work/build-out.txt")
[ "$(echo "$cmds" | wc -l)" = 3 ] || { echo "expected 3 build commands"; exit 2; }
( set +u; source $P/.spack/spack-build-env.txt; set -u
  cd $B/Plugins/EDM4hep
  echo "$cmds" | while IFS= read -r c; do echo "+ ${c:0:160}..."; bash -c "$c"; done )

# cmake install: the build RPATH is replaced in place by the install RPATH, with NUL padding to the old length
# (cmake's file(RPATH_CHANGE)). The install RPATH comes from the spack spec; it is taken from the image's library.
python3 - $B/lib/libActsPluginEDM4hep.so $P/lib/libActsPluginEDM4hep.so <<'PY'
import sys
lib, ref = sys.argv[1:]
d = bytearray(open(lib, "rb").read())
r = open(ref, "rb").read()
old = b"/tmp/root/spack-stage/spack-stage-acts-44.99.99-colliderml-arrow-lnywcfu62aua4tljvjsnhvlqfdard7od/spack-build-lnywcfu/lib:"
i = d.find(old)
assert i >= 0 and d.find(old, i + 1) < 0, "build RPATH not found exactly once"
k = r.find(b"$ORIGIN/../lib:")
assert k >= 0 and r.find(b"$ORIGIN/../lib:", k + 1) < 0, "install RPATH not found exactly once"
new = r[k:r.index(b"\0", k)]
end = d.index(b"\0", i)
assert len(new) <= end - i
d[i:end] = new + b"\0" * (end - i - len(new))
open(lib, "wb").write(d)
PY
mkdir -p "$OUT"
install -m 0644 $B/lib/libActsPluginEDM4hep.so "$OUT/libActsPluginEDM4hep.so"
sha256sum "$OUT/libActsPluginEDM4hep.so"
rm -rf "$work" $STAGE $CW
