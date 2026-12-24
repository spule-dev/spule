#!/usr/bin/env bash
# Copyright 2026 spule-dev
# SPDX-License-Identifier: Apache-2.0
#
# Offline test matrix for install.sh. Every system command the installer may call (apt-get,
# sudo, modprobe, systemctl, curl, cmake, cargo, ...) is a stub that only logs its arguments;
# system files live under a fake root (SPULE_INSTALL_TEST_ROOT). PATH contains only the stubs
# and a fixed list of harmless real tools, so a missing stub fails instead of touching the host.
#
#   tests/installer/test_install.sh            # all cases
#   tests/installer/test_install.sh model rdma # cases whose name contains one of the words

set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
INSTALL="$HERE/../../install.sh"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/spule-install-test.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

REAL_TOOLS=(bash sh env cat cp mv rm ln mkdir rmdir ls chmod install dirname basename readlink
  realpath mktemp grep sed awk sort uniq head tail cut tr wc tee diff cmp stat df du find
  sha256sum printf sleep date touch true false python3 tar gzip xargs id nproc seq)

PASS=0 FAIL=0
FAILED=()

# ----------------------------------------------------------------------------------------
# Stubs
# ----------------------------------------------------------------------------------------

make_stubs() {
  local bin=$1 t
  mkdir -p "$bin"
  for t in "${REAL_TOOLS[@]}"; do
    local p
    p=$(command -v "$t") || { echo "missing real tool $t" >&2; exit 1; }
    ln -sf "$p" "$bin/$t"
  done
  # "id" is stubbed below (group membership); keep the real one reachable for the stub.
  ln -sf "$(command -v id)" "$bin/real-id"
  rm -f "$bin/id"
  cat >"$bin/stub" <<'EOF'
#!/usr/bin/env bash
# Generic stub: logs "name args" to $CALLS, then mimics the command for the test.
name=${0##*/}
printf '%s %s\n' "$name" "$*" >>"$CALLS"
R=$SPULE_INSTALL_TEST_ROOT
case $name in
  uname)
    case ${1:-} in -r) echo "$FAKE_KVER" ;; -m) echo x86_64 ;; *) echo Linux ;; esac ;;
  lspci) echo "c5:00.0 Display controller [0380]: Advanced Micro Devices, Inc. [AMD/ATI] $FAKE_PCI (rev c1)" ;;
  rocminfo) echo "  Name: gfx1151" ;;
  dpkg-query)
    pkg=${!#}
    if [[ $* == *Version* ]]; then
      [[ $pkg == libibverbs1 ]] && { cat "$STATE/ibv_version" 2>/dev/null || echo "61.0-2ubuntu3"; exit 0; }
      exit 1
    fi
    if grep -qx "$pkg" "$STATE/installed" 2>/dev/null; then echo "install ok installed"; exit 0; fi
    exit 1 ;;
  sudo)
    [[ ${1:-} == -v ]] && exit 0
    exec "$@" ;;
  apt-get)
    if [[ ${1:-} == install || $* == *" install "* ]]; then
      for a in "$@"; do
        case $a in -*|install|env|DEBIAN_FRONTEND=*) ;; *) echo "$a" >>"$STATE/installed" ;; esac
        if [[ $a == amdrocm-llvm-dev10.1 ]]; then
          mkdir -p "$R/opt/rocm/core-10.1/lib/llvm/bin" "$R/opt/rocm/core-10.1/lib/cmake/hip"
          : >"$R/opt/rocm/core-10.1/lib/llvm/bin/clang++"; chmod +x "$R/opt/rocm/core-10.1/lib/llvm/bin/clang++"
          : >"$R/opt/rocm/core-10.1/lib/libamdhip64.so"
        fi
        if [[ $a == rocm-hip-runtime-dev ]]; then
          mkdir -p "$R/opt/rocm-7.2.4/lib/llvm/bin" "$R/opt/rocm-7.2.4/lib/cmake/hip"
          : >"$R/opt/rocm-7.2.4/lib/llvm/bin/clang++"; chmod +x "$R/opt/rocm-7.2.4/lib/llvm/bin/clang++"
          : >"$R/opt/rocm-7.2.4/lib/libamdhip64.so"
        fi
      done
    fi
    exit 0 ;;
  id)
    case "${1:-}" in
      -un) echo tester ;;
      -nG) if [[ -n ${2:-} ]]; then cat "$STATE/groups_db"; else cat "$STATE/groups_now"; fi ;;
      *) exec real-id "$@" ;;
    esac ;;
  usermod) echo "tester render video" >"$STATE/groups_db" ;;
  curl)
    out="" url="" resume=0
    while (( $# )); do
      case $1 in -o) out=$2; shift ;; -C) resume=1; shift ;; -H|-K|--retry|--retry-delay|--noproxy|--max-time) shift ;; -*) ;; *) url=$1 ;; esac
      shift
    done
    case $url in
      *rocm.gpg.key) echo "FAKE-KEY" ;;
      *huggingface.co/api/models/*) cat "$STATE/hf_tree.json" ;;
      *huggingface.co/*/resolve/*)
        f=${url##*/}
        [[ -f $STATE/fail_download ]] && exit 22
        if (( resume )) && [[ -f $out ]]; then
          local_sz=$(stat -c %s "$out")
          want_sz=$(stat -c %s "$STATE/files/$f")
          (( local_sz == want_sz )) && { echo "curl: (22) The requested URL returned error: 416" >&2; exit 22; }
        fi
        cat "$STATE/files/$f" >"$out" ;;
      *health) [[ -f $STATE/healthy ]] || exit 7 ;;
      *github.com/linux-rdma/rdma-core/releases/*) cp "$STATE/rdma-core.tar.gz" "$out" ;;
      *) echo "curl stub: unexpected url $url" >&2; exit 6 ;;
    esac ;;
  gpg)
    if [[ $* == *--dearmor* ]]; then cat; exit 0; fi
    if [[ $* == *--show-keys* ]]; then
      if [[ -f $STATE/gpg_multi ]]; then
        printf 'pub:u:4096:1:AAA:::\nfpr:::::::::%s:\npub:u:4096:1:BBB:::\nfpr:::::::::DEADBEEFDEADBEEFDEADBEEFDEADBEEFDEADBEEF:\n' \
          "${FAKE_FPR:-CA8BB4727A47B4D09B4EE8969386B48A1A693C5C}"
      else
        printf 'pub:u:4096:1:AAA:::\nfpr:::::::::%s:\n' "${FAKE_FPR:-CA8BB4727A47B4D09B4EE8969386B48A1A693C5C}"
      fi
      exit 0
    fi ;;
  apt-cache)
    if [[ ${1:-} == show ]]; then
      [[ -f $STATE/no_apt_headers && ${2:-} == linux-headers-* ]] && exit 100
      exit 0
    fi ;;
  cmake)
    case ${1:-} in
      --version) echo "cmake version ${FAKE_CMAKE:-3.31.6}" ;;
      --preset) mkdir -p "build/$2" ;;
      --build) [[ -f $STATE/fail_build ]] && { echo "error: kaputt"; exit 1; }; : ;;
    esac ;;
  cargo)
    if [[ ${1:-} == --version ]]; then
      [[ -f $STATE/cargo_no_default ]] && { echo "error: rustup could not choose a version of cargo" >&2; exit 1; }
      echo "cargo ${FAKE_RUST:-1.90.0} (stub)"; exit 0
    fi
    mkdir -p app/target/release
    cat >app/target/release/spule <<'SP'
#!/usr/bin/env bash
echo "spule stub $*" >>"$CALLS"
[[ -f $STATE/selftest_fail ]] && exit 1
exit 0
SP
    chmod +x app/target/release/spule ;;
  rustup)
    [[ ${1:-} == default ]] && rm -f "$STATE/cargo_no_default"
    exit 0 ;;
  readelf)
    if [[ -f $STATE/no_runpath ]]; then echo " 0x1 (NEEDED) Shared library: [libc.so.6]"
    else echo " 0x000000000000001d (RUNPATH)            Library runpath: [$ROCM_LIB]"; fi ;;
  ldd) echo "	libamdhip64.so.7 => $ROCM_LIB/libamdhip64.so.7 (0x0)" ;;
  sg) shift; [[ $1 == -c ]] && shift; eval "$1" ;;
  timeout) shift; exec "$@" ;;
  systemctl)
    case "$*" in
      *show-environment*) exit 0 ;;
      *" show "*)
        if [[ -f $STATE/crashloop ]]; then printf 'ActiveState=activating\nSubState=auto-restart\nNRestarts=2\n'
        else printf 'ActiveState=active\nSubState=running\nNRestarts=0\n'; fi ;;
      *is-enabled*) [[ -f $STATE/enabled_${!#} ]] && echo enabled || echo disabled ;;
      *is-active*) [[ -f $STATE/active ]] && echo active || echo inactive ;;
      *"restart spule-usb4-rdma"*) [[ -f $STATE/start_fail ]] && exit 1 ;;
      *" enable "*) touch "$STATE/enabled_${!#}" ;;
    esac ;;
  loginctl) [[ ${1:-} == show-user ]] && echo no ;;
  modinfo)
    case ${!#} in
      thunderbolt_ibverbs) [[ -f $STATE/have_module || -f $STATE/dkms_done ]] && echo "/lib/modules/$FAKE_KVER/updates/dkms/thunderbolt_ibverbs.ko" ;;
      thunderbolt) echo "/lib/modules/$FAKE_KVER/kernel/drivers/thunderbolt/thunderbolt.ko" ;;
    esac ;;
  dkms) [[ -f $STATE/dkms_done ]] && echo "thunderbolt-ringfix/7.3.1.2, $FAKE_KVER, x86_64: installed" ;;
  mokutil) echo "SecureBoot ${FAKE_SB:-disabled}" ;;
  ibv_devinfo) echo "state: PORT_ACTIVE (4)" ;;
  git)
    if [[ ${1:-} == clone ]]; then mkdir -p "${!#}"; cp -r "$STATE/donnerkeule/." "${!#}/"; fi
    if [[ ${3:-} == status && -f $STATE/git_dirty ]]; then echo " M install.sh"; fi
    if [[ ${3:-} == pull && -f $STATE/git_pull_fails ]]; then echo "fatal: Not possible to fast-forward" >&2; exit 128; fi
    if [[ ${3:-} == rev-parse ]]; then
      cat "$STATE/git_head" 2>/dev/null || echo "0d38536259aba36563df7e8e831da7d35e6cb5b9"
    fi
    exit 0 ;;
  ninja) [[ ${1:-} == -C ]] && { mkdir -p "$(dirname "$2/$3")"; : >"$2/$3"; } ;;
  patch) [[ -f $STATE/patch_fail_verbs ]] && exit 1; exit 0 ;;
  modprobe|rmmod|ip|udevadm|update-grub) : ;;
  install-strix-halo.sh) : ;;
  spule_test_rdma) [[ -f $STATE/rdmatest_fail ]] && exit 1; exit 0 ;;
  *) echo "stub: no behaviour for $name" >&2 ;;
esac
exit 0
EOF
  chmod +x "$bin/stub"
  for t in uname lspci rocminfo dpkg-query sudo apt-get apt-cache id usermod curl gpg cmake cargo rustup readelf ldd \
           sg timeout systemctl loginctl modinfo dkms mokutil ibv_devinfo git modprobe rmmod ip udevadm \
           update-grub ninja patch; do
    ln -sf stub "$bin/$t"
  done
}

STUBS="$WORK/stubs"
make_stubs "$STUBS"

# ----------------------------------------------------------------------------------------
# Fake machine
# ----------------------------------------------------------------------------------------

KV_NEW="7.3.1-generic"
KV_OLD="7.0.0-48-generic"

new_case() {
  # new_case NAME: fresh fake root, home, state and source tree for one test
  CASE=$1
  T="$WORK/$CASE"
  R="$T/root" H="$T/home" S="$T/state" SRC="$T/src"
  mkdir -p "$R/etc/default/grub.d" "$R/proc" "$R/dev" "$H" "$S" \
    "$R/sys/class/kfd/kfd/topology/nodes/1" "$R/sys/class/drm/card1/device" \
    "$R/opt/rocm/core-10.1/lib/llvm/bin" "$R/opt/rocm/core-10.1/lib/cmake/hip" \
    "$R/usr/lib/x86_64-linux-gnu/libibverbs" "$R/usr/lib/udev/rules.d" "$R/etc/libibverbs.d" \
    "$SRC/app" "$SRC/core/include" "$S/files"
  printf 'PRETTY_NAME="Ubuntu 26.04.1 LTS"\nNAME="Ubuntu"\nVERSION_ID="26.04"\nID=ubuntu\n' >"$R/etc/os-release"
  echo "MemTotal:       131000000 kB" >"$R/proc/meminfo"
  echo "BOOT_IMAGE=/boot/vmlinuz ro quiet amdgpu.gttsize=122880 ttm.pages_limit=31457280" >"$R/proc/cmdline"
  echo 1073741824 >"$R/sys/class/drm/card1/device/mem_info_vram_total"
  echo 128849018880 >"$R/sys/class/drm/card1/device/mem_info_gtt_total"
  printf 'cpu_cores_count 0\ngfx_target_version 110501\n' >"$R/sys/class/kfd/kfd/topology/nodes/1/properties"
  : >"$R/dev/kfd"
  : >"$R/opt/rocm/core-10.1/lib/llvm/bin/clang++"; chmod +x "$R/opt/rocm/core-10.1/lib/llvm/bin/clang++"
  : >"$R/opt/rocm/core-10.1/lib/libamdhip64.so"
  : >"$R/usr/lib/x86_64-linux-gnu/libibverbs/librxe-rdmav59.so"
  : >"$R/usr/lib/x86_64-linux-gnu/libibverbs/libusb4_rdma-rdmav59.so"
  echo "driver usb4_rdma" >"$R/etc/libibverbs.d/usb4_rdma.driver"
  echo 'ACTION=="add", SUBSYSTEM=="infiniband", PROGRAM="rdma_rename %k NAME_FALLBACK"' \
    >"$R/usr/lib/udev/rules.d/60-rdma-persistent-naming.rules"
  echo '{"version": 6}' >"$SRC/CMakePresets.json"
  : >"$SRC/app/Cargo.toml"; : >"$SRC/core/include/spule_api.h"
  printf '%s\n' build-essential cmake ninja-build pkg-config git curl ca-certificates libibverbs-dev python3 \
    rdma-core ibverbs-utils ibverbs-providers perftest kmod iproute2 coreutils gnupg xz-utils patch \
    libnl-3-dev libnl-route-3-dev libudev-dev dkms libibverbs1 >"$S/installed"
  echo "tester adm sudo video render" >"$S/groups_now"
  cp "$S/groups_now" "$S/groups_db"
  # fake donnerkeule checkout (copied by the git clone stub)
  mkdir -p "$S/donnerkeule/tools" "$S/donnerkeule/packaging/rdma-core-patches"
  : >"$S/donnerkeule/dkms.conf"
  : >"$S/donnerkeule/packaging/rdma-core-patches/series"
  # shellcheck disable=SC2016  # expanded by the generated script
  printf '#!/bin/sh\necho "install-strix-halo.sh $*" >>"$CALLS"\ntouch "$STATE/dkms_done"\n' >"$S/donnerkeule/tools/install-strix-halo.sh"
  chmod +x "$S/donnerkeule/tools/install-strix-halo.sh"
  KVER_CASE=$KV_NEW PCI_CASE="Strix Halo [Radeon 8060S Graphics] [1002:1586]" FPR_CASE="" RUST_CASE="" SB_CASE=disabled
  : >"$S/calls"
}

run_inst() {
  # run_inst args...: runs install.sh in the fake environment, sets RC and OUT
  OUT=$(cd "$T" && env -i PATH="${PATH_CASE:-$STUBS}" HOME="$H" TMPDIR="$T" LANG=C.UTF-8 TERM=dumb NO_COLOR=1 \
    SPULE_INSTALL_TEST_ROOT="$R" SPULE_INSTALL_NO_TTY=1 SPULE_INSTALL_RAIL_WAIT=1 CALLS="$S/calls" STATE="$S" \
    FAKE_KVER="$KVER_CASE" FAKE_PCI="$PCI_CASE" FAKE_FPR="$FPR_CASE" FAKE_RUST="$RUST_CASE" FAKE_SB="$SB_CASE" \
    ROCM_LIB="/opt/rocm/core-10.1/lib" \
    bash "$INSTALL" --src "$SRC" "$@" 2>&1)
  RC=$?
}

# ----------------------------------------------------------------------------------------
# Assertions
# ----------------------------------------------------------------------------------------

CASE_OK=1
check() { # check "description" condition...
  local d=$1
  shift
  if "$@"; then :; else CASE_OK=0; printf '    FAIL: %s\n' "$d"; fi
}
rc_is() { [[ $RC == "$1" ]] || { printf '    (exit status %s, expected %s)\n' "$RC" "$1"; return 1; }; }
out_has() { grep -qF -- "$1" <<<"$OUT"; }
out_lacks() { ! grep -qF -- "$1" <<<"$OUT"; }
called() { grep -qE -- "$1" "$S/calls"; }
not_called() { ! grep -qE -- "$1" "$S/calls"; }
file_has() { [[ -f $1 ]] && grep -qF -- "$2" "$1"; }

end_case() {
  if (( CASE_OK )); then
    PASS=$((PASS + 1)); printf 'ok    %s\n' "$CASE"
  else
    FAIL=$((FAIL + 1)); FAILED+=("$CASE"); printf 'FAIL  %s\n' "$CASE"
    printf '%s\n' "$OUT" | tail -n 25 | sed 's/^/    | /'
  fi
  CASE_OK=1
}

want() {
  local w
  (( ${#FILTER[@]} == 0 )) && return 0
  for w in "${FILTER[@]}"; do [[ $1 == *"$w"* ]] && return 0; done
  return 1
}
FILTER=("$@")

# files (not the stub call log) of the fake root, home and source tree
snapshot() { (cd "$1" && find root home src -printf '%y %p %s %m\n' | sort; find root home src -type f -exec sha256sum {} + | sort); }

# ----------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------

if want dryrun_changes_nothing; then
  new_case dryrun_changes_nothing
  before=$(snapshot "$T")
  run_inst --dry-run --role leader --peer node2
  after=$(snapshot "$T")
  check "exit 0" rc_is 0
  check "says dry run" out_has "Dry run: nothing was changed"
  check "no sudo/apt/modprobe executed" not_called '^(sudo|apt-get|modprobe|rmmod|usermod|update-grub|ip) '
  check "no systemctl changes" not_called '^systemctl (--user )?(enable|restart|start|daemon-reload)'
  check "no downloads" not_called '^(curl|git) '
  check "no build" not_called '^(cmake --preset|cmake --build|cargo build)'
  check "files unchanged" test "$before" == "$after"
  check "shows the modprobe options it would write" out_has "creating /etc/modprobe.d/thunderbolt-ibverbs.conf"
  end_case
fi

if want not_strix_halo; then
  new_case not_strix_halo
  printf 'gfx_target_version 110000\n' >"$R/sys/class/kfd/kfd/topology/nodes/1/properties"
  PCI_CASE="Navi 31 [Radeon RX 7900 XTX] [1002:744c]"
  run_inst --dry-run --role single
  check "exit 1" rc_is 1
  check "explains gfx1151" out_has "no AMD Strix Halo GPU (gfx1151) found"
  end_case
fi

if want strix_halo_without_kfd; then
  new_case strix_halo_without_kfd
  rm -rf "$R/sys/class/kfd" "$R/dev/kfd"
  run_inst --dry-run --role single
  check "exit 0 (warning only)" rc_is 0
  check "warns about the driver" out_has "amdgpu/KFD driver is not active"
  end_case
fi

if want unsupported_distro; then
  new_case unsupported_distro
  printf 'PRETTY_NAME="Fedora Linux 43"\nID=fedora\nVERSION_ID=43\n' >"$R/etc/os-release"
  run_inst --dry-run --role single
  check "exit 1" rc_is 1
  check "names the supported releases" out_has "supports Ubuntu 24.04 and 26.04"
  check "gives a hint" out_has "--allow-unsupported"
  run_inst --dry-run --role single --allow-unsupported
  check "--allow-unsupported continues" rc_is 0
  end_case
fi

if want no_tty_without_yes; then
  new_case no_tty_without_yes
  run_inst
  check "exit 1" rc_is 1
  check "explains --yes" out_has "answer everything up front with --yes"
  end_case
fi

if want yes_needs_role; then
  new_case yes_needs_role
  run_inst --yes
  check "exit 1" rc_is 1
  check "asks for --role" out_has "--yes needs the setup as well"
  run_inst --dry-run
  check "dry run still guesses" rc_is 0
  end_case
fi

if want ram_too_small_for_tp1; then
  new_case ram_too_small_for_tp1
  echo "MemTotal:       63000000 kB" >"$R/proc/meminfo"
  run_inst --dry-run --role single
  check "exit 1" rc_is 1
  check "points to TP=2" out_has "--role leader on node 1"
  run_inst --dry-run --role worker
  check "TP=2 allowed with 64 GB" rc_is 0
  end_case
fi

if want big_vram_carveout; then
  new_case big_vram_carveout
  echo "MemTotal:       30000000 kB" >"$R/proc/meminfo"
  echo $((96 * 1073741824)) >"$R/sys/class/drm/card1/device/mem_info_vram_total"
  run_inst --dry-run --role single --only gtt
  check "exit 2 (manual BIOS step)" rc_is 2
  check "asks for a smaller BIOS reservation" out_has "UMA Frame Buffer Size"
  end_case
fi

if want rocm10_install; then
  new_case rocm10_install
  rm -rf "$R/opt/rocm"
  run_inst --yes --role single --only rocm
  check "exit 0" rc_is 0
  check "repo file" file_has "$R/etc/apt/sources.list.d/rocmradeon.list" "rocmradeon/apt/26.16 resolute main"
  check "key installed" file_has "$R/etc/apt/keyrings/rocm.gpg" "FAKE-KEY"
  check "packages" called '^apt-get .*install -y amdrocm-base10.1 .*amdrocm-llvm-dev10.1'
  check "no amdgpu-dkms" not_called 'amdgpu-dkms'
  run_inst --yes --role single --only rocm
  check "second run: nothing to do" out_has "ROCm found at /opt/rocm/core-10.1"
  end_case
fi

if want rocm7_on_2404; then
  new_case rocm7_on_2404
  rm -rf "$R/opt/rocm"
  printf 'PRETTY_NAME="Ubuntu 24.04.3 LTS"\nVERSION_ID="24.04"\nID=ubuntu\n' >"$R/etc/os-release"
  run_inst --yes --role single --only rocm
  check "exit 0" rc_is 0
  check "noble 7.2.4 repo" file_has "$R/etc/apt/sources.list.d/rocm.list" "repo.radeon.com/rocm/apt/7.2.4 noble main"
  check "apt pin" file_has "$R/etc/apt/preferences.d/repo-radeon-pin-600" "Pin-Priority: 600"
  check "meta package" called '^apt-get .*install -y rocm-hip-runtime-dev'
  check "preset rocm7" out_has "preset rocm7"
  end_case
fi

if want rocm_key_mismatch; then
  new_case rocm_key_mismatch
  rm -rf "$R/opt/rocm"
  FPR_CASE="0000000000000000000000000000000000000000"
  run_inst --yes --role single --only rocm
  check "exit 1" rc_is 1
  check "fingerprint error" out_has "expected CA8BB4727A47B4D09B4EE8969386B48A1A693C5C"
  check "key not installed" test ! -e "$R/etc/apt/keyrings/rocm.gpg"
  end_case
fi

if want rocm_declined_no_tty; then
  new_case rocm_declined_no_tty
  rm -rf "$R/opt/rocm"
  run_inst --role single --only rocm,build
  check "exit 1 (needs an answer)" rc_is 1
  check "no apt call" not_called '^apt-get '
  end_case
fi

if want gpu_access_groups; then
  new_case gpu_access_groups
  echo "tester adm sudo" >"$S/groups_now"; cp "$S/groups_now" "$S/groups_db"
  run_inst --yes --role single --only gpu-access
  check "exit 2 (re-login)" rc_is 2
  check "usermod" called '^usermod -aG render,video tester'
  check "asks to log in again" out_has "log out and back in"
  end_case
fi

if want gtt_dropin; then
  new_case gtt_dropin
  echo "BOOT_IMAGE=/boot/vmlinuz ro quiet splash" >"$R/proc/cmdline"
  run_inst --yes --role single --only gtt
  check "exit 2 (reboot)" rc_is 2
  check "drop-in values" file_has "$R/etc/default/grub.d/90-spule-gtt.cfg" "amdgpu.gttsize=122880 ttm.pages_limit=31457280"
  check "update-grub" called '^update-grub'
  : >"$S/calls"
  run_inst --yes --role single --only gtt
  check "second run: no update-grub" not_called '^update-grub'
  check "second run: reboot reminder" out_has "reboot so the GTT setting"
  end_case
fi

if want build_and_selftest; then
  new_case build_and_selftest
  run_inst --yes --role single --only build
  check "exit 0" rc_is 0
  check "configure with preset" called '^cmake --preset rocm10'
  check "cargo with core dir" called "^cargo build --manifest-path app/Cargo.toml --release"
  check "binary installed" test -x "$H/.local/bin/spule"
  check "RUNPATH checked" out_has "found through the RUNPATH"
  check "selftest run" called '^spule stub inspect --hip-selftest'
  : >"$S/calls"
  run_inst --yes --role single --only build
  check "re-run: binary up to date" out_has ".local/bin/spule is up to date"
  end_case
fi

if want build_no_runpath; then
  new_case build_no_runpath
  touch "$S/no_runpath"
  run_inst --yes --role single --only build
  check "exit 1" rc_is 1
  check "RUNPATH error" out_has "has no RUNPATH"
  end_case
fi

if want build_failure_shows_log; then
  new_case build_failure_shows_log
  touch "$S/fail_build"
  run_inst --yes --role single --only build
  check "exit 1" rc_is 1
  check "shows the log tail" out_has "error: kaputt"
  check "gives a hint" out_has "retry with --jobs 2"
  end_case
fi

if want build_old_rust; then
  new_case build_old_rust
  RUST_CASE="1.75.0"
  run_inst --yes --role single --only build
  check "with rustup: updates stable" called '^rustup update stable'
  # without rustup (distribution cargo): stop with a hint
  PATH_CASE="$T/stubs-norustup"
  mkdir -p "$PATH_CASE"
  for f in "$STUBS"/*; do [[ ${f##*/} == rustup ]] || ln -s "$f" "$PATH_CASE/${f##*/}"; done
  run_inst --yes --role single --only build
  unset PATH_CASE
  check "exit 1" rc_is 1
  check "explains the Rust version" out_has "older than 1.85"
  end_case
fi

if want selftest_failure; then
  new_case selftest_failure
  touch "$S/selftest_fail"
  run_inst --yes --role single --only build
  check "exit 1" rc_is 1
  check "explains" out_has "the HIP self-test failed"
  end_case
fi

hf_fixture() {
  printf '{"a":1}\n' >"$S/files/config.json"
  printf '{"t":1}\n' >"$S/files/tokenizer.json"
  head -c 4096 /dev/zero >"$S/files/model.safetensors"
  local sha
  sha=$(sha256sum "$S/files/model.safetensors" | awk '{ print $1 }')
  [[ ${1:-} == badsha ]] && sha=$(printf '%064d' 0)
  cat >"$S/hf_tree.json" <<EOF
[{"type":"directory","path":"sub"},
 {"type":"file","path":"config.json","size":8},
 {"type":"file","path":"tokenizer.json","size":8},
 {"type":"file","path":"model.safetensors","size":4096,"lfs":{"oid":"$sha","size":4096}}]
EOF
}

if want model_download; then
  new_case model_download
  hf_fixture
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "exit 0" rc_is 0
  check "files" test -f "$T/model/model.safetensors" -a -f "$T/model/config.json"
  check "sha checked" out_has "checking SHA-256 of model.safetensors"
  check "marker" file_has "$T/model/.spule-download-complete" "@sc_4.12bpw"
  : >"$S/calls"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "re-run: no network" not_called '^curl '
  check "re-run: complete" out_has "model complete in"
  end_case
fi

if want model_bad_checksum; then
  new_case model_bad_checksum
  hf_fixture badsha
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "exit 1" rc_is 1
  check "checksum error" out_has "SHA-256 mismatch"
  check "no marker" test ! -e "$T/model/.spule-download-complete"
  end_case
fi

if want model_corrupt_rerun; then
  new_case model_corrupt_rerun
  hf_fixture badsha
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "exit 1" rc_is 1
  check "broken file deleted" test ! -e "$T/model/model.safetensors" -a ! -e "$T/model/model.safetensors.part"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "re-run: still refused" rc_is 1
  check "re-run: no marker" test ! -e "$T/model/.spule-download-complete"
  # a full-size file that never passed the check (no marker) is hashed and fetched again
  hf_fixture
  head -c 4096 /dev/urandom >"$T/model/model.safetensors"
  : >"$S/calls"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "existing corrupt file: exit 0" rc_is 0
  check "existing corrupt file: re-downloaded" called 'resolve/sc_4.12bpw/model.safetensors'
  check "existing corrupt file: now good" cmp -s "$T/model/model.safetensors" "$S/files/model.safetensors"
  # verified files are not hashed again when only the marker is missing
  rm "$T/model/.spule-download-complete"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "verified: no re-hash" out_lacks "checking SHA-256 of model.safetensors"
  check "verified: marker again" test -f "$T/model/.spule-download-complete"
  end_case
fi

if want model_verify_interrupted; then
  # A re-check that finds a broken file and cannot replace it must not leave "complete" behind.
  new_case model_verify_interrupted
  hf_fixture
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "complete at first" test -f "$T/model/.spule-download-complete"
  head -c 4096 /dev/urandom >"$T/model/model.safetensors"
  touch "$S/fail_download"
  run_inst --yes --role single --only model --model-dir "$T/model" --verify-model
  check "download fails" rc_is 1
  check "no longer marked complete" test ! -e "$T/model/.spule-download-complete"
  rm "$S/fail_download"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "next run repairs it" cmp -s "$T/model/model.safetensors" "$S/files/model.safetensors"
  check "complete again" test -f "$T/model/.spule-download-complete"
  end_case
fi

if want model_dir_tilde; then
  new_case model_dir_tilde
  # shellcheck disable=SC2088  # the installer has to expand it (typed at a prompt)
  run_inst --dry-run --role single --only model --model-dir '~/models/nemo' --src src
  check "tilde expanded" out_has "downloading to $H/models/nemo"
  check "relative --src made absolute" out_has "source: $T/src"
  end_case
fi

if want model_download_fails; then
  new_case model_download_fails
  hf_fixture
  touch "$S/fail_download"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "exit 1" rc_is 1
  check "resume hint" out_has "it resumes where it stopped"
  end_case
fi

if want rdma_old_kernel; then
  new_case rdma_old_kernel
  KVER_CASE=$KV_OLD
  run_inst --yes --role worker --only rdma
  check "exit 2 (manual)" rc_is 2
  check "kernel guide" out_has "install Linux 7.2 or newer for TP=2"
  check "mainline hint" out_has "kernel.ubuntu.com/mainline"
  check "no driver build" not_called '(install-strix-halo|dkms|modprobe)'
  end_case
fi

if want rdma_worker_setup; then
  new_case rdma_worker_setup
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$R/etc/NetworkManager/conf.d"
  run_inst --yes --role worker --only rdma
  check "exit 2 (other node pending)" rc_is 2
  check "clones donnerkeule" called '^git clone --quiet https://github.com/neuhaus/donnerkeule.git'
  check "driver via DKMS, no H2H" called "^install-strix-halo.sh --kver $KV_NEW --no-h2h"
  check "modprobe.d blacklist" file_has "$R/etc/modprobe.d/thunderbolt-ibverbs.conf" "blacklist thunderbolt_ibverbs"
  check "modprobe.d options" file_has "$R/etc/modprobe.d/thunderbolt-ibverbs.conf" "options thunderbolt_ibverbs roce_netdev=tbv0 dmabuf_verbs=0"
  check "worker address" file_has "$R/etc/default/spule-usb4-rdma" "TBV0_ADDR=10.77.0.2/24"
  check "helper" test -x "$R/usr/local/sbin/spule-usb4-rdma"
  check "unit" file_has "$R/etc/systemd/system/spule-usb4-rdma.service" "ExecStart=/usr/local/sbin/spule-usb4-rdma up"
  check "udev exclusion" file_has "$R/etc/udev/rules.d/60-rdma-persistent-naming.rules" 'KERNEL!="usb4_rdma*"'
  check "NM unmanaged" file_has "$R/etc/NetworkManager/conf.d/90-spule-tbv0.conf" "interface-name:tbv0"
  check "enable" called '^systemctl enable spule-usb4-rdma.service'
  check "pinned donnerkeule" called '^git -C .* checkout --quiet 0d38536259aba36563df7e8e831da7d35e6cb5b9'
  check "new driver: reboot step" out_has "reboot this node"
  check "new driver: no start before the reboot" not_called 'restart spule-usb4-rdma'
  : >"$S/calls"
  touch "$S/have_module"
  run_inst --yes --role worker --only rdma
  check "re-run: start" called '^systemctl restart spule-usb4-rdma.service'
  check "re-run: explains missing peer" out_has "appear once the other node runs the same setup"
  check "re-run: files up to date" out_has "/etc/modprobe.d/thunderbolt-ibverbs.conf is up to date"
  check "re-run: no install -D" not_called '^install -D'
  check "re-run: no daemon-reload" not_called 'daemon-reload'
  check "re-run: no driver build" not_called 'install-strix-halo'
  end_case
fi

if want rdma_provider_checksum; then
  new_case rdma_provider_checksum
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$T/tarsrc/rdma-core-61.0"
  touch "$S/have_module" "$S/dkms_done"
  rm "$R/usr/lib/x86_64-linux-gnu/libibverbs/libusb4_rdma-rdmav59.so" "$R/etc/libibverbs.d/usb4_rdma.driver"
  echo fake >"$T/tarsrc/rdma-core-61.0/README"
  tar -czf "$S/rdma-core.tar.gz" -C "$T/tarsrc" rdma-core-61.0
  run_inst --yes --role worker --only rdma
  check "61.0: wrong tarball refused" out_has "the rdma-core 61.0 tarball has the wrong SHA-256"
  check "61.0: exit 1" rc_is 1
  check "61.0: nothing installed" test ! -e "$R/usr/lib/x86_64-linux-gnu/libibverbs/libusb4_rdma-rdmav59.so"
  echo "99.0-1" >"$S/ibv_version"
  : >"$S/calls"
  run_inst --yes --role worker --only rdma
  check "unknown version: manual step" out_has "no SHA-256 is known for rdma-core 99.0"
  check "unknown version: no download" not_called 'rdma-core/releases'
  check "unknown version: exit 2" rc_is 2
  run_inst --yes --role worker --only rdma --allow-unsupported
  check "--allow-unsupported: built" test -e "$R/usr/lib/x86_64-linux-gnu/libibverbs/libusb4_rdma-rdmav59.so"
  check "--allow-unsupported: driver file" file_has "$R/etc/libibverbs.d/usb4_rdma.driver" "driver usb4_rdma"
  end_case
fi

if want rdma_service_start_fails; then
  new_case rdma_service_start_fails
  mkdir -p "$R/lib/modules/$KV_NEW/build"
  touch "$S/have_module" "$S/dkms_done" "$S/start_fail"
  run_inst --yes --role worker --only rdma
  check "exit 2, not 1" rc_is 2
  check "explains" out_has "find out why spule-usb4-rdma.service failed"
  end_case
fi

if want rdma_backup_foreign_config; then
  new_case rdma_backup_foreign_config
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$R/etc/modprobe.d"
  touch "$S/have_module"
  printf 'blacklist thunderbolt_net\noptions thunderbolt_ibverbs roce_netdev=tbv0\n' >"$R/etc/modprobe.d/thunderbolt-ibverbs.conf"
  run_inst --yes --role leader --peer node2 --only rdma --dmabuf-verbs 1
  check "backup made" file_has "$R/etc/modprobe.d/thunderbolt-ibverbs.conf.bak-spule" "roce_netdev=tbv0"
  check "dmabuf 1 written" file_has "$R/etc/modprobe.d/thunderbolt-ibverbs.conf" "dmabuf_verbs=1"
  check "leader address" file_has "$R/etc/default/spule-usb4-rdma" "TBV0_ADDR=10.77.0.1/24"
  end_case
fi

if want rdma_module_in_use_mismatch; then
  new_case rdma_module_in_use_mismatch
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$R/sys/module/thunderbolt_ibverbs/parameters"
  touch "$S/have_module"
  echo Y >"$R/sys/module/thunderbolt_ibverbs/parameters/dmabuf_verbs"
  echo 2 >"$R/sys/module/thunderbolt_ibverbs/refcnt"
  run_inst --yes --role worker --only rdma
  check "exit 2" rc_is 2
  check "does not restart" not_called 'restart spule-usb4-rdma'
  check "tells to stop spule" out_has "stop spule on both nodes"
  end_case
fi

if want rdma_secure_boot; then
  new_case rdma_secure_boot
  mkdir -p "$R/lib/modules/$KV_NEW/build"
  SB_CASE=enabled
  touch "$S/have_module"
  run_inst --yes --role worker --only rdma
  check "MOK hint" out_has "mokutil --import"
  end_case
fi

if want rdma_h2h_needs_board; then
  new_case rdma_h2h_needs_board
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$R/sys/class/dmi/id"
  echo "OTHER-BOARD" >"$R/sys/class/dmi/id/board_name"
  run_inst --yes --role worker --only rdma --h2h
  check "refuses other boards" out_has "only for the Sixunited AXB35-02 board"
  check "still --no-h2h" called "^install-strix-halo.sh .*--no-h2h"
  new_case rdma_h2h_axb35
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$R/sys/class/dmi/id"
  echo "AXB35-02" >"$R/sys/class/dmi/id/board_name"
  run_inst --yes --role worker --only rdma
  check "without --h2h: BIOS hint" out_has "BIOS older than 1.10"
  check "without --h2h: --no-h2h" called "^install-strix-halo.sh .*--no-h2h"
  : >"$S/calls"
  run_inst --yes --role worker --only rdma --h2h
  check "with --h2h: warning" out_has "can hang the machine"
  check "with --h2h: H2H enabled" not_called "^install-strix-halo.sh .*--no-h2h"
  end_case
fi

if want rdma_test_pair; then
  new_case rdma_test_pair
  mkdir -p "$SRC/build/rocm10" "$R/sys/class/infiniband/usb4_rdma0"
  ln -sf "$STUBS/stub" "$SRC/build/rocm10/spule_test_rdma"
  run_inst --yes --role worker --only rdma-test
  check "worker waits on port" called '^spule_test_rdma --rank 1 --peer :29600'
  check "passed" out_has "RDMA test passed"
  : >"$S/calls"
  run_inst --yes --role leader --peer node2 --only rdma-test
  check "leader connects" called '^spule_test_rdma --rank 0 --peer node2:29600'
  touch "$S/rdmatest_fail"
  run_inst --yes --role leader --peer node2 --only rdma-test
  check "failure: exit 2" rc_is 2
  check "failure: checklist" out_has "HELLO ... -110"
  end_case
fi

if want service_units; then
  new_case service_units
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  touch "$S/healthy"
  run_inst --yes --role single --only service --model-dir "$T/model"
  u="$H/.config/systemd/user/spule.service"
  check "exit 0" rc_is 0
  check "TP=1 flags" file_has "$u" "--max-context 1048576 --mtp-drafts 3 --prefix-cache-slots 12"
  check "loopback" file_has "$u" "--host 127.0.0.1 --port 8102"
  check "no nonexistent network-online.target" test "$(grep -c 'network-online.target' "$u")" -le 1
  check "enabled" called '^systemctl --user enable spule.service'
  check "linger" called '^loginctl enable-linger tester'
  check "health" out_has "spule answers on http://127.0.0.1:8102"
  run_inst --yes --role leader --peer node2 --only service --model-dir "$T/model"
  check "leader flags" file_has "$u" "--world-size 2 --rdma-peer node2:29500"
  run_inst --yes --role worker --only service --model-dir "$T/model"
  w="$H/.config/systemd/user/spule-worker.service"
  check "worker unit" file_has "$w" "worker --model $T/model --max-context 1048576 --mtp-drafts 3 --rdma-peer :29500"
  end_case
fi

if want service_tp2_waits_for_rdma; then
  new_case service_tp2_waits_for_rdma
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  run_inst --yes --role leader --peer node2 --only service --model-dir "$T/model"
  check "no devices: not started" not_called '^systemctl --user restart'
  check "no devices: manual step" out_has "once ibv_devices lists usb4_rdma* on both nodes"
  check "context note for the worker" out_has "./install.sh --role worker --max-context 1048576"
  mkdir -p "$R/sys/class/infiniband/usb4_rdma0"
  touch "$S/healthy"
  : >"$S/calls"
  run_inst --yes --role leader --peer node2 --only service --model-dir "$T/model"
  check "devices: started" called '^systemctl --user restart spule.service'
  check "saved context: no note" out_lacks "./install.sh --role worker --max-context"
  end_case
fi

if want service_crash_loop; then
  new_case service_crash_loop
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  touch "$S/crashloop"
  run_inst --yes --role single --only service --model-dir "$T/model"
  check "exit 1" rc_is 1
  check "reports the crash" out_has "spule.service failed to start"
  end_case
fi

if want service_restart_after_rebuild; then
  new_case service_restart_after_rebuild
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  touch "$S/healthy" "$S/active"
  run_inst --yes --role single --only service --model-dir "$T/model"
  : >"$S/calls"
  run_inst --yes --role single --only service --model-dir "$T/model"
  check "unchanged: no restart" not_called '^systemctl --user restart'
  check "unchanged: running" out_has "spule.service is running"
  : >"$S/calls"
  run_inst --yes --role single --only build,service --model-dir "$T/model"
  check "new binary: restart" called '^systemctl --user restart spule.service'
  end_case
fi

if want service_64gb_node; then
  new_case service_64gb_node
  echo "MemTotal:       63000000 kB" >"$R/proc/meminfo"
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  run_inst --yes --role worker --only service --model-dir "$T/model"
  check "smaller context" file_has "$H/.config/systemd/user/spule-worker.service" "--max-context 262144"
  end_case
fi

if want service_without_build; then
  new_case service_without_build
  run_inst --yes --role single --only service --model-dir "$T/model"
  check "exit 2" rc_is 2
  check "skips with a hint" out_has "./install.sh --only build"
  end_case
fi

if want saved_answers; then
  new_case saved_answers
  run_inst --yes --role worker --only gpu-access --tbv0-addr 10.77.1.2/24
  check "config written" file_has "$H/.config/spule/install.conf" "ROLE=worker"
  run_inst --yes --only gpu-access
  check "role reused" out_has "TP=2, node 2 (worker)"
  check "tells where" out_has "install.conf are reused"
  run_inst --yes --role single --only gpu-access
  check "command line wins" out_has "one machine (TP=1)"
  end_case
fi

if want bad_options; then
  new_case bad_options
  run_inst --role triple
  check "role" out_has "--role must be single, leader or worker"
  run_inst --only rocm,frobnicate
  check "step" out_has "unknown step 'frobnicate'"
  run_inst --tbv0-addr 10.0.0.1
  check "cidr" out_has "--tbv0-addr must look like"
  run_inst --bogus
  check "unknown option" out_has "unknown option: --bogus"
  run_inst --help
  check "help" out_has "Usage: ./install.sh [options]"
  end_case
fi

if want curl_pipe_mode; then
  new_case curl_pipe_mode
  OUT=$(cd "$T" && env -i PATH="$STUBS" HOME="$H" TMPDIR="$T" NO_COLOR=1 SPULE_INSTALL_TEST_ROOT="$R" \
    SPULE_INSTALL_NO_TTY=1 CALLS="$S/calls" STATE="$S" FAKE_KVER="$KV_NEW" bash -s -- --dry-run <"$INSTALL" 2>&1)
  RC=$?
  check "exit 0" rc_is 0
  check "clone plan" out_has "git clone https://github.com/spule-dev/spule.git $H/.local/src/spule"
  check "nothing cloned" not_called '^git '
  end_case
fi

if want helper_script; then
  new_case helper_script
  mkdir -p "$R/lib/modules/$KV_NEW/build"
  touch "$S/have_module"
  run_inst --yes --role worker --only rdma
  helper="$R/usr/local/sbin/spule-usb4-rdma"
  sys="$T/sys"
  conf="$T/conf"
  printf 'TBV0_ADDR=10.77.0.2/24\nDMABUF_VERBS=0\n' >"$conf"
  hb="$T/helperbin"
  mkdir -p "$hb"
  for t in "${REAL_TOOLS[@]}"; do ln -sf "$STUBS/$t" "$hb/$t"; done
  cat >"$hb/modprobe" <<'EOF'
#!/bin/sh
echo "modprobe $*" >>"$CALLS"
if [ "$1" = thunderbolt_ibverbs ]; then
  mkdir -p "$SPULE_SYSFS/module/thunderbolt_ibverbs/parameters"
  v=N; case "$*" in *dmabuf_verbs=1*) v=Y ;; esac
  echo $v >"$SPULE_SYSFS/module/thunderbolt_ibverbs/parameters/dmabuf_verbs"
  n="(null)"; case "$*" in *roce_netdev=tbv0*) n=tbv0 ;; esac
  echo "$n" >"$SPULE_SYSFS/module/thunderbolt_ibverbs/parameters/roce_netdev"
  echo 0 >"$SPULE_SYSFS/module/thunderbolt_ibverbs/refcnt"
fi
EOF
  cat >"$hb/rmmod" <<'EOF'
#!/bin/sh
echo "rmmod $*" >>"$CALLS"
rm -rf "$SPULE_SYSFS/module/$1"
EOF
  # shellcheck disable=SC2016  # expanded by the generated script
  printf '#!/bin/sh\necho "ip $*" >>"$CALLS"\n[ "$1 $2" = "link show" ] && exit 1\nexit 0\n' >"$hb/ip"
  chmod +x "$hb/modprobe" "$hb/rmmod" "$hb/ip"
  hrun() { env -i PATH="$hb" CALLS="$S/calls" SPULE_SYSFS="$sys" SPULE_USB4_CONF="$conf" sh "$helper" "$@" 2>&1; }

  : >"$S/calls"; rm -rf "$sys"; mkdir -p "$sys"
  OUT=$(hrun up); RC=$?
  check "up: loads with 0" called '^modprobe thunderbolt_ibverbs roce_netdev=tbv0 dmabuf_verbs=0'
  check "up: tbv0 created" called '^ip link add tbv0 type dummy'
  check "up: exit 0" rc_is 0

  : >"$S/calls"
  echo Y >"$sys/module/thunderbolt_ibverbs/parameters/dmabuf_verbs"
  OUT=$(hrun up); RC=$?
  check "mismatch idle: rmmod (not modprobe -r)" called '^rmmod thunderbolt_ibverbs'
  check "mismatch idle: reloaded" test "$(cat "$sys/module/thunderbolt_ibverbs/parameters/dmabuf_verbs")" == N

  : >"$S/calls"
  echo Y >"$sys/module/thunderbolt_ibverbs/parameters/dmabuf_verbs"
  echo 2 >"$sys/module/thunderbolt_ibverbs/refcnt"
  OUT=$(hrun up); RC=$?
  check "mismatch busy: exit 1" rc_is 1
  check "mismatch busy: no rmmod" not_called '^rmmod'
  check "mismatch busy: says stop spule" out_has "stop spule first"

  : >"$S/calls"
  echo N >"$sys/module/thunderbolt_ibverbs/parameters/dmabuf_verbs"
  OUT=$(hrun up); RC=$?
  check "match: no reload" not_called '^(rmmod|modprobe thunderbolt_ibverbs)'
  check "match: exit 0" rc_is 0

  : >"$S/calls"
  echo "(null)" >"$sys/module/thunderbolt_ibverbs/parameters/roce_netdev"
  echo 0 >"$sys/module/thunderbolt_ibverbs/refcnt"
  OUT=$(hrun up); RC=$?
  check "no roce_netdev idle: reloaded" called '^rmmod thunderbolt_ibverbs'
  check "no roce_netdev idle: tbv0 now" test "$(cat "$sys/module/thunderbolt_ibverbs/parameters/roce_netdev")" == tbv0

  echo 2 >"$sys/module/thunderbolt_ibverbs/refcnt"
  OUT=$(hrun down); RC=$?
  check "down busy: refused" rc_is 1
  echo 0 >"$sys/module/thunderbolt_ibverbs/refcnt"
  OUT=$(hrun down); RC=$?
  check "down idle: unloaded" test ! -d "$sys/module/thunderbolt_ibverbs"

  # Config file must be parsed as key=value, never executed as shell code
  printf 'TBV0_ADDR=10.77.0.2/24\n$(touch "%s/pwned")\nDMABUF_VERBS=0\n' "$T" >"$conf"
  OUT=$(hrun status); RC=$?
  check "helper config: no shell eval" test ! -e "$T/pwned"
  end_case
fi

if want regression_gpg_multikey; then
  new_case regression_gpg_multikey
  rm -rf "$R/opt/rocm"
  touch "$S/gpg_multi"
  run_inst --yes --role single --only rocm
  check "exit 1 on multi-key keyring" rc_is 1
  check "key not installed" test ! -e "$R/etc/apt/keyrings/rocm.gpg"
  end_case
fi

if want regression_model_resume_416; then
  new_case regression_model_resume_416
  hf_fixture
  mkdir -p "$T/model"
  cp "$S/files/model.safetensors" "$T/model/model.safetensors.part"
  run_inst --yes --role single --only model --model-dir "$T/model"
  check "full-size .part verified without HTTP 416" rc_is 0
  check "no curl for completed .part" not_called 'resolve/sc_4.12bpw/model.safetensors'
  check "moved into place" test -f "$T/model/model.safetensors" -a ! -e "$T/model/model.safetensors.part"
  end_case
fi

if want regression_systemd_quoting; then
  new_case regression_systemd_quoting
  mdir="$T/my model %100"
  mkdir -p "$H/.local/bin" "$mdir"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$mdir/config.json"; echo '{}' >"$mdir/tokenizer.json"; : >"$mdir/m.safetensors"
  touch "$S/healthy"
  run_inst --yes --role single --only service --model-dir "$mdir" --host ::1 --port 8102
  u="$H/.config/systemd/user/spule.service"
  check "exit 0" rc_is 0
  check "systemd double-quoted with %% escape" file_has "$u" "\"$T/my model %%100\""
  check "IPv6 health bracketed" called 'http://\[::1\]:8102/health'
  check "invalid port rejected" bash -c "
    OUT=\$(env -i PATH=\"$STUBS\" HOME=\"$H\" TMPDIR=\"$T\" NO_COLOR=1 SPULE_INSTALL_TEST_ROOT=\"$R\" SPULE_INSTALL_NO_TTY=1 CALLS=\"$S/calls\" STATE=\"$S\" FAKE_KVER=\"$KVER_CASE\" FAKE_PCI=\"$PCI_CASE\" bash \"$INSTALL\" --src \"$SRC\" --port 99999 2>&1) && exit 1 || grep -q 'between 1 and 65535' <<<\"\$OUT\"
  "
  end_case
fi

if want regression_gtt_carveout_and_grub; then
  new_case regression_gtt_carveout_and_grub
  echo "MemTotal:       30000000 kB" >"$R/proc/meminfo"
  echo $((96 * 1073741824)) >"$R/sys/class/drm/card1/device/mem_info_vram_total"
  echo $((16 * 1073741824)) >"$R/sys/class/drm/card1/device/mem_info_gtt_total"
  echo "BOOT_IMAGE=/boot/vmlinuz ro quiet amdgpu.gttsize=24576 ttm.pages_limit=6291456" >"$R/proc/cmdline"
  run_inst --yes --role single --only gtt
  check "exit 2 (reboot + BIOS)" rc_is 2
  check "writes ~119 GiB target, not 24 GiB" file_has "$R/etc/default/grub.d/90-spule-gtt.cfg" "amdgpu.gttsize=121856 ttm.pages_limit=31195136 ttm.page_pool_size=31195136 kho=off"
  # Simulate previous update-grub failure: drop-in exists, grub.cfg lacks the limit
  mkdir -p "$R/boot/grub"
  echo "linux /boot/vmlinuz ro quiet" >"$R/boot/grub/grub.cfg"
  : >"$S/calls"
  run_inst --yes --role single --only gtt
  check "missing from grub.cfg: re-runs update-grub" called '^update-grub'
  end_case
fi

if want regression_rocm7_ignored_on_2604; then
  new_case regression_rocm7_ignored_on_2604
  rm -rf "$R/opt/rocm"
  mkdir -p "$R/opt/rocm-7.2.4/lib/llvm/bin" "$R/opt/rocm-7.2.4/lib/cmake/hip"
  : >"$R/opt/rocm-7.2.4/lib/llvm/bin/clang++"; chmod +x "$R/opt/rocm-7.2.4/lib/llvm/bin/clang++"
  : >"$R/opt/rocm-7.2.4/lib/libamdhip64.so"
  run_inst --dry-run --role single --only rocm
  check "26.04 auto selects ROCm 10, not stale ROCm 7" out_has "preset rocm10"
  end_case
fi

if want regression_rustup_no_default_and_cmake_rdma_cache; then
  new_case regression_rustup_no_default_and_cmake_rdma_cache
  touch "$S/cargo_no_default"
  mkdir -p "$SRC/build/rocm10"
  echo "_spule_ibverbs_library:FILEPATH=_spule_ibverbs_library-NOTFOUND" >"$SRC/build/rocm10/CMakeCache.txt"
  run_inst --yes --role single --only build
  check "exit 0" rc_is 0
  check "sets default toolchain" called '^rustup default stable'
  check "unsets stale ibverbs cache" called '^cmake --preset rocm10 -U _spule_ibverbs_include_dir -U _spule_ibverbs_library'
  end_case
fi

if want regression_mainline_headers_and_50_patch; then
  new_case regression_mainline_headers_and_50_patch
  touch "$S/no_apt_headers"
  run_inst --yes --role worker --only rdma
  check "exit 1 (no headers)" rc_is 1
  check "does not ask apt for missing mainline headers" not_called 'apt-get .*linux-headers-'
  check "helpful headers error reached" out_has "no kernel headers for $KV_NEW"
  # Verify 50.0 checksum is enforced on fake tarball, and 0003 verbs.h failure is skipped under -DENABLE_STATIC=0
  mkdir -p "$R/lib/modules/$KV_NEW/build" "$T/tarsrc/rdma-core-50.0"
  touch "$S/have_module" "$S/dkms_done" "$S/patch_fail_verbs"
  rm "$R/usr/lib/x86_64-linux-gnu/libibverbs/libusb4_rdma-rdmav59.so" "$R/etc/libibverbs.d/usb4_rdma.driver"
  echo "50.0-2build2" >"$S/ibv_version"
  echo "0003-libibverbs-verbs.h-declare-verbs_provider_usb4_rdma.patch" >"$S/donnerkeule/packaging/rdma-core-patches/series"
  : >"$S/donnerkeule/packaging/rdma-core-patches/0003-libibverbs-verbs.h-declare-verbs_provider_usb4_rdma.patch"
  echo fake >"$T/tarsrc/rdma-core-50.0/README"
  tar -czf "$S/rdma-core.tar.gz" -C "$T/tarsrc" rdma-core-50.0
  run_inst --yes --role worker --only rdma
  check "50.0: wrong tarball refused" out_has "the rdma-core 50.0 tarball has the wrong SHA-256"
  echo "55.0-1" >"$S/ibv_version"
  run_inst --yes --role worker --only rdma --allow-unsupported
  check "0003 patch failure skipped under ENABLE_STATIC=0" out_has "skipping static-only patch"
  end_case
fi

if want regression_unrelated_src_no_pull; then
  new_case regression_unrelated_src_no_pull
  mkdir -p "$T/other/.git"
  OUT=$(cd "$T" && env -i PATH="$STUBS" HOME="$H" TMPDIR="$T" LANG=C.UTF-8 TERM=dumb NO_COLOR=1 \
    SPULE_INSTALL_TEST_ROOT="$R" SPULE_INSTALL_NO_TTY=1 CALLS="$S/calls" STATE="$S" \
    FAKE_KVER="$KVER_CASE" FAKE_PCI="$PCI_CASE" bash "$INSTALL" --src "$T/other" --yes --role single 2>&1)
  RC=$?
  check "exit 1" rc_is 1
  check "no git pull on unrelated repo" not_called '^git -C .* pull'
  check "refuses non-spule dir" out_has "exists but is not a spule checkout"
  end_case
fi

if want regression_second_run_through_curl; then
  # The README's "curl ... | bash" command, run again after it cloned spule the first time.
  new_case regression_second_run_through_curl
  clone="$H/.local/src/spule"
  mkdir -p "$clone/.git"
  cp -r "$SRC/." "$clone/"
  # shellcheck disable=SC2016  # expanded by the generated script
  printf '#!/usr/bin/env bash\necho "installer from clone: $*"\n' >"$clone/install.sh"
  piped_run() {
    OUT=$(cd "$T" && env -i PATH="$STUBS" HOME="$H" TMPDIR="$T" LANG=C.UTF-8 TERM=dumb NO_COLOR=1 \
      SPULE_INSTALL_TEST_ROOT="$R" SPULE_INSTALL_NO_TTY=1 CALLS="$S/calls" STATE="$S" \
      FAKE_KVER="$KVER_CASE" FAKE_PCI="$PCI_CASE" bash -s -- "$@" 2>&1 <"$INSTALL")
    RC=$?
  }
  piped_run --yes --role single
  check "exit 0" rc_is 0
  check "clone is updated" called "^git -C $clone pull --ff-only"
  check "continues with the clone's installer" out_has "installer from clone: --src $clone --yes --role single"
  : >"$S/calls"; touch "$S/git_pull_fails"
  piped_run --yes --role single
  check "failed update: warns" out_has "the update of $clone failed"
  check "failed update: still continues" out_has "installer from clone: --src $clone"
  rm "$S/git_pull_fails"; : >"$S/calls"; touch "$S/git_dirty"
  piped_run --yes --role single
  check "local changes: no pull" not_called '^git -C .* pull'
  check "local changes: still continues" out_has "installer from clone: --src $clone"
  rm "$S/git_dirty"; : >"$S/calls"
  piped_run --dry-run --role single
  check "dry run: no pull" not_called '^git -C .* pull'
  check "dry run: continues" out_has "installer from clone: --src $clone --dry-run"
  end_case
fi

if want regression_service_keeps_api_key; then
  new_case regression_service_keeps_api_key
  mkdir -p "$H/.local/bin" "$T/model" "$H/.config/systemd/user"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  touch "$S/healthy"
  u="$H/.config/systemd/user/spule.service" e="$H/.config/spule/env"
  service_run() { run_inst --yes --role single --only service --model-dir "$T/model" "$@"; }
  # with_unit LINE...: a unit written by the installer whose [Service] part was edited by hand
  with_unit() {
    rm -rf "$H/.config/spule" "$u" "$u.bak-spule"
    { printf '# Installed by spule install.sh (role: single).\n[Service]\n'; printf '%s\n' "$@"; } >"$u"
    chmod 644 "$u"
  }
  key_is() { [[ "$(grep -c SPULE_API_KEY "$e")" == 1 ]] && grep -qxF "SPULE_API_KEY=\"$1\"" "$e"; }
  mode_is() { [[ "$(stat -c %a "$2")" == "$1" ]]; }
  unit_clean() { ! grep -qE -- 'sk-geheim|--api-key|SPULE_API_KEY' "$u"; }

  with_unit "ExecStart=$H/.local/bin/spule serve --api-key sk-geheim1 --port 8102"
  service_run
  check "exit 0" rc_is 0
  check "key moved" key_is 'sk-geheim1'
  check "key file 0600" mode_is 600 "$e"
  check "unit reads the key file" file_has "$u" "EnvironmentFile=-$e"
  check "no key in the unit" unit_clean
  check "backup 0600" mode_is 600 "$u.bak-spule"
  check "key not printed" out_lacks "sk-geheim1"
  check "key not in a command" not_called 'sk-geheim1'
  chmod 644 "$e"
  service_run --port 9000
  check "second run keeps the key" key_is 'sk-geheim1'
  check "second run restores 0600" mode_is 600 "$e"
  check "second run changed the port" file_has "$u" "--port 9000"
  check "one EnvironmentFile line" test "$(grep -c '^EnvironmentFile=' "$u")" == 1
  check "second run does not print it" out_lacks "sk-geheim1"

  # shellcheck disable=SC2016  # literal systemd text
  with_unit 'ExecStart=/x/spule serve \' '  --port 8102 \' '  "--api-key=sk-a\"b\\c%%d$$e f"'
  service_run
  # shellcheck disable=SC2016
  check "quoted key on a continued line" key_is 'sk-a\"b\\c%d\$e f'
  check "quoted key not printed" out_lacks "sk-a"

  with_unit 'Environment="SPULE_API_KEY=sk-env" FOO=bar' "EnvironmentFile=$T/own.env" "ExecStart=/x/spule serve"
  service_run
  check "key from Environment=" key_is 'sk-env'
  check "own EnvironmentFile kept" file_has "$u" "EnvironmentFile=$T/own.env"
  check "Environment= key not printed" out_lacks "sk-env"

  with_unit "ExecStart=/x/spule serve --api-key sk-neu"
  mkdir -p "$H/.config/spule"; printf 'OTHER=1\nSPULE_API_KEY=sk-alt\n' >"$e"
  service_run
  check "command line wins" key_is 'sk-neu'
  check "other lines stay" file_has "$e" "OTHER=1"

  with_unit "EnvironmentFile=-$e" 'Environment=SPULE_API_KEY=sk-unit' "ExecStart=/x/spule serve"
  mkdir -p "$H/.config/spule"; printf 'SPULE_API_KEY="sk-datei"\n' >"$e"
  service_run
  check "key file in use wins over Environment=" key_is 'sk-datei'

  with_unit "ExecStart=/x/spule serve --api-key sk-geheim3" "ExecStart=" "ExecStart=/x/spule serve"
  service_run
  check "a key that was reset does not come back" test ! -e "$e"
  check "old backup made private" mode_is 600 "$u.bak-spule"

  # shellcheck disable=SC2016
  with_unit 'ExecStart=/x/spule serve --api-key ${MY_KEY}'
  before=$(sha256sum "$u")
  service_run
  check "unreadable key: stops" rc_is 1
  check "unreadable key: explains" out_has "in a way this installer cannot read"
  check "unreadable key: unit untouched" test "$before" == "$(sha256sum "$u")"

  with_unit "ExecStart=/x/spule serve --api-key sk-geheim2"
  before=$(snapshot "$T")
  run_inst --dry-run --role single --only service --model-dir "$T/model"
  check "dry run: files unchanged" test "$before" == "$(snapshot "$T")"
  check "dry run: key not printed" out_lacks "sk-geheim2"

  rm -rf "$H/.config/spule" "$u"
  service_run --host 0.0.0.0
  check "open host without a key: warns" out_has "without an API key"
  check "no key: no key file" test ! -e "$e"
  mkdir -p "$H/.config/spule"; printf 'SPULE_API_KEY=x\n' >"$e"
  service_run --host 0.0.0.0
  check "open host with a key: quiet" out_lacks "without an API key"
  end_case
fi

if want regression_worker_restarts_after_clean_exit; then
  new_case regression_worker_restarts_after_clean_exit
  mkdir -p "$H/.local/bin" "$T/model"
  printf '#!/bin/sh\n' >"$H/.local/bin/spule"; chmod +x "$H/.local/bin/spule"
  echo '{}' >"$T/model/config.json"; echo '{}' >"$T/model/tokenizer.json"; : >"$T/model/m.safetensors"
  touch "$S/healthy"
  for role in single leader worker; do
    run_inst --yes --role "$role" --peer node2 --only service --model-dir "$T/model"
    u="$H/.config/systemd/user/spule.service" policy=on-failure
    [[ $role == worker ]] && u="$H/.config/systemd/user/spule-worker.service" policy=always
    check "$role: Restart=$policy" grep -qx "Restart=$policy" "$u"
    check "$role: waits between restarts" grep -qx "RestartSec=15" "$u"
  done
  check "worker unit has no key file" test "$(grep -c EnvironmentFile "$u")" == 0
  end_case
fi

if want regression_rdma_systemd_and_role_switch; then
  new_case regression_rdma_systemd_and_role_switch
  mkdir -p "$R/lib/modules/$KV_NEW/build"
  touch "$S/have_module" "$S/dkms_done"
  run_inst --yes --role leader --peer node2 --only rdma
  check "DefaultDependencies=no in boot unit" file_has "$R/etc/systemd/system/spule-usb4-rdma.service" "DefaultDependencies=no"
  check "leader tbv0 saved" file_has "$H/.config/spule/install.conf" "TBV0_ADDR=10.77.0.1/24"
  run_inst --yes --role worker --only rdma
  check "switching role resets tbv0 to .2" file_has "$R/etc/default/spule-usb4-rdma" "TBV0_ADDR=10.77.0.2/24"
  end_case
fi

if want regression_only_glob_and_space; then
  new_case regression_only_glob_and_space
  run_inst --only 'rocm build'
  check "space-separated --only rejected" rc_is 1
  run_inst --only '*'
  check "glob in --only rejected" rc_is 1
  end_case
fi

printf '\n%d passed, %d failed\n' "$PASS" "$FAIL"
(( FAIL == 0 )) || { printf 'failed: %s\n' "${FAILED[*]}"; exit 1; }
