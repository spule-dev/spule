#!/usr/bin/env bash
# Copyright 2026 spule-dev
# SPDX-License-Identifier: Apache-2.0
#
# install.sh: interactive installer for spule on AMD Strix Halo (gfx1151), Ubuntu 24.04 / 26.04.
#
#   ./install.sh                  # after git clone: asks before every change
#   ./install.sh --dry-run        # only checks and shows what it would do
#   ./install.sh --yes --role single
#   curl -fsSL https://raw.githubusercontent.com/spule-dev/spule/main/install.sh | bash
#
# Steps (each one checks first and skips what is already done, so the script can be re-run):
#   rocm        ROCm 10.1 (Ubuntu 26.04) or ROCm 7.2.4 (Ubuntu 24.04), if missing
#   gpu-access  membership in the render/video groups (/dev/kfd)
#   gtt         kernel parameters that let the GPU use most of the RAM (GRUB drop-in)
#   build       build core/ (CMake preset) and app/ (cargo), install ~/.local/bin/spule,
#               run `spule inspect --hip-selftest`
#   model       download the NemoChonk-Nano-95B-A7B EXL3 checkpoint (sc_4.12bpw)
#   rdma        TP=2 only: donnerkeule USB4 RDMA driver, libibverbs provider, tbv0, module options
#   rdma-test   TP=2 only: spule_test_rdma between both nodes
#   service     systemd user unit for `spule serve` (or `spule worker` on node 2)
#
# Run ./install.sh --help for all options.

set -Eeuo pipefail

# ----------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------

SPULE_GIT_URL="https://github.com/spule-dev/spule.git"
DONNERKEULE_GIT_URL="https://github.com/neuhaus/donnerkeule.git"
# Tested donnerkeule commit: install-strix-halo.sh from it runs as root, so it is pinned.
DONNERKEULE_PIN="0d38536259aba36563df7e8e831da7d35e6cb5b9"
# SHA-256 of the rdma-core release tarballs the usb4_rdma provider is built from (the same
# file as Ubuntu's rdma-core_<version>.orig.tar.gz).
declare -A RDMA_CORE_SHA256=(
  [50.0]="405b9dd551120da9d1b8944c5ad24ab1f478fb13caedf5bf0d47053a6d6e20cc"
  [61.0]="340be509137103677ea30798d6ffe64a991148dae333b79a5bc0744e219fde2f"
)
MODEL_REPO="turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3"
MODEL_REV="sc_4.12bpw"
MODEL_APPROX_GIB=49

ROCM_KEY_URL="https://repo.radeon.com/rocm/rocm.gpg.key"
ROCM_KEY_FPR="CA8BB4727A47B4D09B4EE8969386B48A1A693C5C"
ROCM10_REPO_VERSION="${SPULE_ROCM10_REPO_VERSION:-26.16}"
ROCM10_PREFIX="/opt/rocm/core-10.1"
ROCM10_PACKAGES=(amdrocm-base10.1 amdrocm-sysdeps10.1 amdrocm-runtime10.1 amdrocm-runtime-dev10.1
                 amdrocm-llvm10.1 amdrocm-llvm-dev10.1)
ROCM7_PREFIX="/opt/rocm-7.2.4"
ROCM7_PACKAGES=(rocm-hip-runtime-dev)

MIN_CMAKE="3.24"
MIN_RUST="1.85"
MIN_KERNEL_GPU="6.14"
MIN_KERNEL_RDMA="7.2"
GFX_TARGET_VERSION="110501"   # gfx1151 in the KFD topology
PCI_ID_STRIX_HALO="1002:1586"

# Test hook: prefix for every system path this script reads or writes (empty in normal use).
ROOT="${SPULE_INSTALL_TEST_ROOT:-}"

# ----------------------------------------------------------------------------------------
# Options (defaults; the saved config and the command line override them)
# ----------------------------------------------------------------------------------------

DRY_RUN=0
ASSUME_YES=0
ROLE=""                 # single | leader | worker
ROCM_CHOICE="auto"      # auto | 10 | 7
ONLY=""
SKIP=""
PREFIX="$HOME/.local"
SRC_DIR=""
MODEL_DIR=""
PEER=""
TBV0_ADDR=""
DMABUF_VERBS="0"
RDMA_PORT="29500"
RDMA_TEST_PORT="29600"
HTTP_HOST="127.0.0.1"
HTTP_PORT="8102"
MAX_CONTEXT=""
JOBS=""
WITH_CONTROL=0
ALLOW_UNSUPPORTED=0
RINGFIX=1
H2H=0
VERIFY_MODEL=0
DONNERKEULE_DIR=""
DONNERKEULE_REF="$DONNERKEULE_PIN"

# ----------------------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------------------

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  C_B=$'\e[1m' C_G=$'\e[32m' C_Y=$'\e[33m' C_R=$'\e[31m' C_C=$'\e[36m' C_D=$'\e[2m' C_0=$'\e[0m'
else
  C_B="" C_G="" C_Y="" C_R="" C_C="" C_D="" C_0=""
fi

MANUAL=()      # steps the user still has to do by hand (printed at the end)
DONE=()        # short log of what changed
WARNINGS=0

step()  { printf '\n%s== %s%s\n' "$C_B$C_C" "$*" "$C_0"; }
info()  { printf '   %s\n' "$*"; }
ok()    { printf '   %s✓%s %s\n' "$C_G" "$C_0" "$*"; }
warn()  { printf '   %s!%s %s\n' "$C_Y" "$C_0" "$*" >&2; WARNINGS=$((WARNINGS + 1)); }
note_done() { DONE+=("$*"); }
manual() { MANUAL+=("$*"); printf '   %s→ manual step:%s %s\n' "$C_Y" "$C_0" "${*%%$'\n'*}"; }

die() {
  # die "what went wrong" ["how to fix it"]
  printf '\n%sError:%s %s\n' "$C_R$C_B" "$C_0" "$1" >&2
  if [[ -n "${2:-}" ]]; then printf '%sHow to fix:%s %s\n' "$C_B" "$C_0" "$2" >&2; fi
  printf '%sThe installer is safe to re-run once the problem is fixed.%s\n' "$C_D" "$C_0" >&2
  exit 1
}

# shellcheck disable=SC2329  # called from the ERR trap
on_err() {
  local rc=$? line=$1 cmd=$2
  printf '\n%sError:%s command failed (exit %s, install.sh line %s):\n  %s\n' \
    "$C_R$C_B" "$C_0" "$rc" "$line" "$cmd" >&2
  if [[ -n "${LOG_DIR:-}" && -d "${LOG_DIR:-/nonexistent}" ]]; then
    printf 'Logs: %s\n' "$LOG_DIR" >&2
  fi
  printf '%sFix the cause and run the installer again; finished steps are skipped.%s\n' "$C_D" "$C_0" >&2
  exit "$rc"
}
trap 'on_err "$LINENO" "$BASH_COMMAND"' ERR

show_cmd() { printf '   %s$ %s%s\n' "$C_D" "$*" "$C_0"; }

quote_cmd() { local out="" a; for a in "$@"; do out+="$(printf '%q' "$a") "; done; printf '%s' "${out% }"; }

systemd_quote_cmd() {
  # Quotes a command line for systemd ExecStart= (systemd.syntax(7)): rejects newlines/CR,
  # doubles % (specifiers) and $ (env expansion), escapes \ and ", and double-quotes when needed.
  local out="" a
  for a in "$@"; do
    if [[ $a == *$'\n'* || $a == *$'\r'* ]]; then
      die "cannot write a systemd unit with a newline in an argument."
    fi
    a=${a//\\/\\\\}
    a=${a//\"/\\\"}
    a=${a//%/%%}
    a=${a//\$/\$\$}
    if [[ -z $a || $a =~ [[:space:]\'\"\\\%\$\;\#] ]]; then
      out+="\"$a\" "
    else
      out+="$a "
    fi
  done
  printf '%s' "${out% }"
}

systemd_split() {
  # Splits a systemd command line or Environment= value into the array SPLIT: undoes quotes and
  # backslash escapes (systemd.syntax(7)). Returns 1 for anything it does not understand.
  local s=$1 q="" w="" in=0 i c
  SPLIT=()
  for (( i = 0; i < ${#s}; i++ )); do
    c=${s:i:1}
    if [[ $c == "\\" ]]; then
      i=$(( i + 1 ))
      c=${s:i:1}
      case $c in
        "\\" | '"' | "'") w+=$c ;;
        s) w+=" " ;;
        *) return 1 ;;
      esac
      in=1
    elif [[ -n $q ]]; then
      if [[ $c == "$q" ]]; then q=""; else w+=$c; fi
    elif [[ $c == '"' || $c == "'" ]]; then
      q=$c in=1
    elif [[ $c == [[:space:]] ]]; then
      if (( in )); then SPLIT+=("$w"); fi
      w="" in=0
    else
      w+=$c in=1
    fi
  done
  [[ -z $q ]] || return 1
  if (( in )); then SPLIT+=("$w"); fi
}

host_port() {
  # Formats HOST:PORT, bracketing bare IPv6 literals.
  local h=$1 p=$2
  if [[ $h == *:* && $h != \[* ]]; then
    printf '[%s]:%s' "$h" "$p"
  else
    printf '%s:%s' "$h" "$p"
  fi
}

# ----------------------------------------------------------------------------------------
# Questions
# ----------------------------------------------------------------------------------------

have_tty() { [[ -z "${SPULE_INSTALL_NO_TTY:-}" ]] && { : </dev/tty >/dev/tty; } 2>/dev/null; }

need_tty() {
  have_tty && return 0
  die "the installer needs to ask a question but has no terminal ($1)." \
      "run it from a terminal, or answer everything up front with --yes (plus --role, --peer, ... as needed)."
}

confirm() {
  # confirm "question" [default y|n]; --yes and --dry-run answer yes without asking
  local q=$1 def=${2:-y} ans hint="[Y/n]"
  [[ $def == n ]] && hint="[y/N]"
  if (( ASSUME_YES )); then info "$q yes (--yes)"; return 0; fi
  if (( DRY_RUN )); then info "$q yes (dry run)"; return 0; fi
  need_tty "$q"
  while true; do
    printf '   %s?%s %s %s ' "$C_C" "$C_0" "$q" "$hint" >/dev/tty
    if ! IFS= read -r ans </dev/tty; then
      printf '\n' >/dev/tty
      die "input closed while waiting for an answer ($q)." "re-run from a terminal or pass --yes."
    fi
    ans=${ans,,}
    [[ -z $ans ]] && ans=$def
    case $ans in y|yes) return 0 ;; n|no) return 1 ;; esac
  done
}

confirm_danger() {
  # Needs the matching opt-in flag already; asks the user to type "yes" unless --yes.
  local q=$1 ans
  if (( DRY_RUN )); then info "$q (dry run: not asked)"; return 0; fi
  if (( ASSUME_YES )); then info "$q yes (--yes)"; return 0; fi
  need_tty "$q"
  printf '   %s?%s %s Type "yes" to continue: ' "$C_Y" "$C_0" "$q" >/dev/tty
  IFS= read -r ans </dev/tty || ans=""
  [[ $ans == yes ]]
}

ask_value() {
  # ask_value VAR "question" "default" [required]
  local var=$1 q=$2 def=$3 required=${4:-} ans
  if (( ASSUME_YES || DRY_RUN )); then
    if [[ -z $def && -n $required ]]; then
      (( DRY_RUN )) && { printf -v "$var" '%s' "<$var>"; return 0; }
      die "$q: no value given." "pass it on the command line (see ./install.sh --help)."
    fi
    printf -v "$var" '%s' "$def"
    return 0
  fi
  need_tty "$q"
  while true; do
    if [[ -n $def ]]; then
      printf '   %s?%s %s [%s] ' "$C_C" "$C_0" "$q" "$def" >/dev/tty
    else
      printf '   %s?%s %s ' "$C_C" "$C_0" "$q" >/dev/tty
    fi
    if ! IFS= read -r ans </dev/tty; then
      printf '\n' >/dev/tty
      die "input closed while waiting for a value ($q)." "re-run from a terminal or pass it on the command line."
    fi
    [[ -z $ans ]] && ans=$def
    if [[ -n $ans || -z $required ]]; then printf -v "$var" '%s' "$ans"; return 0; fi
  done
}

ask_choice() {
  # ask_choice VAR "question" default_index "label1" "label2" ...  -> VAR=index (1-based)
  local var=$1 q=$2 def=$3 ans i
  shift 3
  if (( ASSUME_YES || DRY_RUN )); then printf -v "$var" '%s' "$def"; return 0; fi
  need_tty "$q"
  printf '   %s?%s %s\n' "$C_C" "$C_0" "$q" >/dev/tty
  i=1
  for label in "$@"; do printf '      %d) %s\n' "$i" "$label" >/dev/tty; i=$((i + 1)); done
  while true; do
    printf '     choice [%s]: ' "$def" >/dev/tty
    if ! IFS= read -r ans </dev/tty; then
      printf '\n' >/dev/tty
      die "input closed while waiting for a choice ($q)." "re-run from a terminal or pass --role."
    fi
    [[ -z $ans ]] && ans=$def
    if [[ $ans =~ ^[0-9]+$ ]] && (( ans >= 1 && ans <= $# )); then printf -v "$var" '%s' "$ans"; return 0; fi
  done
}

# ----------------------------------------------------------------------------------------
# Running commands
# ----------------------------------------------------------------------------------------

SUDO_READY=0
APT_UPDATED=0
TMP=""

cmd_failed() {
  local rc=$1
  shift
  die "this command failed (exit $rc): $*" "read the messages above; fix the cause and re-run the installer."
}

# run / as_root stop the installer when the command fails, also inside functions that are
# called from an if/|| context (where bash ignores set -e). try_run returns the status.
run() {
  # run cmd...: shows the command, executes it unless --dry-run
  show_cmd "$(quote_cmd "$@")"
  (( DRY_RUN )) && return 0
  "$@" || cmd_failed "$?" "$(quote_cmd "$@")"
}

try_run() {
  show_cmd "$(quote_cmd "$@")"
  (( DRY_RUN )) && return 0
  "$@"
}

sudo_prepare() {
  (( SUDO_READY || DRY_RUN )) && return 0
  if (( EUID == 0 )); then SUDO_READY=1; return 0; fi
  command -v sudo >/dev/null 2>&1 ||
    die "this step needs root rights, but sudo is not installed." "install sudo or run the step's commands as root."
  info "This step needs root rights. sudo may ask for your password."
  sudo -v || die "sudo did not grant root rights." "make sure your user may use sudo (group 'sudo'), then re-run."
  SUDO_READY=1
}

as_root() {
  show_cmd "sudo $(quote_cmd "$@")"
  (( DRY_RUN )) && return 0
  sudo_prepare
  if (( EUID == 0 )); then
    "$@" || cmd_failed "$?" "$(quote_cmd "$@")"
  else
    sudo "$@" || cmd_failed "$?" "sudo $(quote_cmd "$@")"
  fi
}

try_root() {
  # like as_root, but a failure is only a warning (for steps that also take effect at boot)
  show_cmd "sudo $(quote_cmd "$@")"
  (( DRY_RUN )) && return 0
  sudo_prepare
  if (( EUID == 0 )); then "$@"; else sudo "$@"; fi || { warn "failed: $*"; return 0; }
}

root_status() {
  # like as_root, but returns the command's status instead of stopping the installer
  show_cmd "sudo $(quote_cmd "$@")"
  (( DRY_RUN )) && return 0
  sudo_prepare
  if (( EUID == 0 )); then "$@"; else sudo "$@"; fi
}

run_logged() {
  # run_logged [-C DIR] NAME cmd...: output goes to $LOG_DIR/NAME.log, the tail is shown on
  # failure (returns 1 then; callers add "|| die ...")
  local dir=. name log
  if [[ $1 == -C ]]; then dir=$2; shift 2; fi
  name=$1
  shift
  log="$LOG_DIR/$name.log"
  show_cmd "$(quote_cmd "$@")"
  info "${C_D}log: $log${C_0}"
  (( DRY_RUN )) && return 0
  if ! (cd "$dir" && "$@") >"$log" 2>&1; then
    printf '   %s--- last lines of %s ---%s\n' "$C_R" "$log" "$C_0" >&2
    tail -n 40 "$log" | sed 's/^/   | /' >&2
    return 1
  fi
}

LAST_CHANGED=0
KEY_PATTERN='--api-key|SPULE_API_KEY'

put_file() {
  # put_file root|user PATH MODE  (content on stdin); sets LAST_CHANGED
  local who=$1 path=$2 mode=$3 dst new
  dst="$ROOT$path"
  [[ $who == user ]] && dst=$path
  new="$TMP/new.$RANDOM"
  cat >"$new"
  LAST_CHANGED=0
  if [[ -f $dst ]] && cmp -s "$new" "$dst"; then
    ok "$path is up to date"
    return 0
  fi
  LAST_CHANGED=1
  if [[ -f $dst ]]; then
    if [[ $who == user ]] && grep -qE -- "$KEY_PATTERN" "$dst"; then
      info "$path changes (the old file contains an API key, so the difference is not shown)"
      info "It is written anew: changes you made by hand, other than the key, are only in the backup."
      run install -m 600 "$dst" "$dst.bak-spule"
      info "backup: $path.bak-spule (contains the key, readable only by you)"
      run install -D -m "$mode" "$new" "$dst"
      (( DRY_RUN )) || note_done "wrote $path"
      return 0
    fi
    info "$path changes:"
    diff -u "$dst" "$new" | tail -n +3 | sed 's/^/     /' || true
    if ! grep -q "spule install.sh" "$dst" 2>/dev/null; then
      if [[ $who == root && $path == /etc/apt/* ]]; then
        local bak="$ROOT/var/backups/spule/${path#/}.bak-spule"
        as_root install -D -m 644 "$dst" "$bak"
        info "backup: /var/backups/spule/${path#/}.bak-spule"
      else
        if [[ $who == root ]]; then as_root cp -a "$dst" "$dst.bak-spule"; else run cp -a "$dst" "$dst.bak-spule"; fi
        info "backup: $path.bak-spule"
      fi
    fi
  else
    info "creating $path"
  fi
  if [[ $who == root ]]; then
    as_root install -D -m "$mode" "$new" "$dst"
  else
    run install -D -m "$mode" "$new" "$dst"
  fi
  (( DRY_RUN )) || note_done "wrote $path"
}

apt_missing() {
  local p
  for p in "$@"; do
    if [[ $p == "linux-headers-$KVER" && -e "$ROOT/lib/modules/$KVER/build" ]]; then continue; fi
    [[ "$(dpkg-query -W -f='${Status}' "$p" 2>/dev/null || true)" == "install ok installed" ]] || printf '%s\n' "$p"
  done
}

apt_update() {
  (( APT_UPDATED && ! ${1:-0} )) && return 0
  as_root apt-get update
  APT_UPDATED=1
}

apt_install() {
  # apt_install "why" pkg...; returns 1 if the user declines
  local why=$1 missing
  shift
  mapfile -t missing < <(apt_missing "$@")
  if (( ${#missing[@]} == 0 )); then ok "packages present ($why)"; return 0; fi
  info "Missing packages ($why): ${missing[*]}"
  if ! confirm "Install them with apt (uses sudo)?"; then
    manual "install the packages: sudo apt install ${missing[*]}"
    return 1
  fi
  apt_update
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
  (( DRY_RUN )) || note_done "apt installed: ${missing[*]}"
}

ver_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" == "$2" ]]; }

kernel_mm() {
  local r
  r=$(uname -r)
  if [[ $r =~ ^([0-9]+)\.([0-9]+) ]]; then printf '%s.%s' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"; else printf '0.0'; fi
}

phase_enabled() {
  local p=$1
  if [[ -n $ONLY ]]; then [[ ",$ONLY," == *",$p,"* ]] || return 1; fi
  [[ ",$SKIP," == *",$p,"* ]] && return 1
  return 0
}

abs_path() {
  # abs_path PATH: expands a leading ~ (answers typed at a prompt are not expanded by the
  # shell) and makes the path absolute
  local p=$1
  # shellcheck disable=SC2088  # the literal "~" is what is matched here
  case $p in
    "~") p=$HOME ;;
    "~/"*) p="$HOME/${p#"~/"}" ;;
  esac
  [[ -z $p || $p == /* ]] || p="$PWD/$p"
  printf '%s' "$p"
}

gib() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1073741824 }'; }

# ----------------------------------------------------------------------------------------
# Saved configuration (~/.config/spule/install.conf): remembers answers for re-runs
# ----------------------------------------------------------------------------------------

CONF_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/spule/install.conf"
CONF_KEYS=(ROLE ROCM_CHOICE MODEL_DIR PEER TBV0_ADDR DMABUF_VERBS HTTP_HOST HTTP_PORT MAX_CONTEXT)
declare -A CLI_SET=()

load_conf() {
  # Saved answers fill in everything that was not given on the command line.
  [[ -r $CONF_FILE ]] || return 0
  local key val k saved_role=""
  while IFS='=' read -r key val || [[ -n $key ]]; do
    [[ $key == ROLE ]] && saved_role=$val
    for k in "${CONF_KEYS[@]}"; do
      if [[ $k == "$key" && -z ${CLI_SET[$k]:-} && -n $val ]]; then printf -v "$k" '%s' "$val"; fi
    done
  done <"$CONF_FILE"
  # Switching between leader and worker on the command line must not inherit the old role's tbv0 IP.
  if [[ -n ${CLI_SET[ROLE]:-} && -n $saved_role && $ROLE != "$saved_role" && -z ${CLI_SET[TBV0_ADDR]:-} ]]; then
    TBV0_ADDR=""
  fi
  CONF_LOADED=1
}
CONF_LOADED=0

save_conf() {
  (( DRY_RUN )) && return 0
  local k
  mkdir -p "$(dirname "$CONF_FILE")"
  {
    echo "# Answers of spule install.sh, reused on the next run. Delete this file to start over."
    for k in "${CONF_KEYS[@]}"; do printf '%s=%s\n' "$k" "${!k}"; done
  } >"$CONF_FILE"
}

# ----------------------------------------------------------------------------------------
# Help and argument parsing
# ----------------------------------------------------------------------------------------

usage() {
  cat <<EOF
spule installer for AMD Strix Halo (gfx1151) on Ubuntu 24.04 / 26.04

Usage: ./install.sh [options]

General:
  --dry-run               only check and show what would happen (changes nothing, no downloads)
  -y, --yes               answer every question with yes (for automation)
  --role ROLE             single  = one machine (TP=1, needs 128 GB RAM)
                          leader  = node 1 of a two-machine USB4 RDMA setup (TP=2)
                          worker  = node 2 of a two-machine setup
  --only LIST             run only these steps (comma-separated, see below)
  --skip LIST             skip these steps
  -h, --help              this help

Steps: rocm, gpu-access, gtt, build, model, rdma, rdma-test, service

Build:
  --rocm 10|7|auto        ROCm toolchain (default: 10.1 on Ubuntu 26.04, 7.2.4 on 24.04)
  --prefix DIR            install prefix for the binary (default: ~/.local -> ~/.local/bin/spule)
  --src DIR               spule source checkout (default: this script's directory, or
                          ~/.local/src/spule when run through curl)
  --jobs N                parallel build jobs (default: half the CPU threads, at most 8)

Model and service:
  --model-dir DIR         where the checkpoint goes (default: ~/models/NemoChonk-...-sc_4.12bpw)
  --verify-model          re-check sizes and SHA-256 of an already downloaded model
  --max-context N         context limit (default depends on RAM; must match on both TP=2 nodes)
  --host ADDR --port N    HTTP bind address of spule serve (default 127.0.0.1:8102)
  --with-control          spule control web UI (not available on main yet; shows a note)

TP=2 (USB4 RDMA, roles leader/worker):
  --peer HOST             leader: LAN hostname or IP of node 2 (the worker)
  --tbv0-addr CIDR        address of the dummy RoCE netdev tbv0
                          (default 10.77.0.1/24 on the leader, .2 on the worker)
  --dmabuf-verbs 0|1      driver mode, must be the same on both nodes (default 0 = native framed)
  --no-ringfix            do not install donnerkeule's patched thunderbolt.ko
  --h2h                   also install the USB4 H2H SMU module (Sixunited AXB35-02 only, risky)
  --donnerkeule-dir DIR   donnerkeule checkout (default: ~/.local/src/donnerkeule)
  --donnerkeule-ref REF   git ref to check out when cloning (default: the tested commit)

Other:
  --allow-unsupported     continue on a distribution other than Ubuntu 24.04 / 26.04, or build
                          the RDMA provider from an rdma-core version without a known checksum

Exit status: 0 = done, 1 = error, 2 = done, but manual steps are left (listed at the end).
Re-running is safe: every step checks what is already in place.
EOF
}

opt() { printf -v "$1" '%s' "$2"; CLI_SET[$1]=1; }

parse_args() {
  while (( $# )); do
    case $1 in
      --dry-run) DRY_RUN=1 ;;
      -y|--yes) ASSUME_YES=1 ;;
      --role) opt ROLE "${2:?--role needs a value}"; shift ;;
      --rocm) opt ROCM_CHOICE "${2:?--rocm needs a value}"; shift ;;
      --only) ONLY=${2:?--only needs a value}; shift ;;
      --skip) SKIP=${2:?--skip needs a value}; shift ;;
      --prefix) PREFIX=${2:?--prefix needs a value}; shift ;;
      --src) SRC_DIR=${2:?--src needs a value}; shift ;;
      --jobs) JOBS=${2:?--jobs needs a value}; shift ;;
      --model-dir) opt MODEL_DIR "${2:?--model-dir needs a value}"; shift ;;
      --verify-model) VERIFY_MODEL=1 ;;
      --max-context) opt MAX_CONTEXT "${2:?--max-context needs a value}"; shift ;;
      --host) opt HTTP_HOST "${2:?--host needs a value}"; shift ;;
      --port) opt HTTP_PORT "${2:?--port needs a value}"; shift ;;
      --with-control) WITH_CONTROL=1 ;;
      --peer) opt PEER "${2:?--peer needs a value}"; shift ;;
      --tbv0-addr) opt TBV0_ADDR "${2:?--tbv0-addr needs a value}"; shift ;;
      --dmabuf-verbs) opt DMABUF_VERBS "${2:?--dmabuf-verbs needs a value}"; shift ;;
      --no-ringfix) RINGFIX=0 ;;
      --h2h) H2H=1 ;;
      --donnerkeule-dir) DONNERKEULE_DIR=${2:?--donnerkeule-dir needs a value}; shift ;;
      --donnerkeule-ref) DONNERKEULE_REF=${2:?--donnerkeule-ref needs a value}; shift ;;
      --allow-unsupported) ALLOW_UNSUPPORTED=1 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option: $1" "see ./install.sh --help" ;;
    esac
    shift
  done
  return 0
}

validate_args() {
  local p list parts=()
  [[ -z $ROLE || $ROLE =~ ^(single|leader|worker)$ ]] || die "--role must be single, leader or worker (got '$ROLE')."
  [[ $ROCM_CHOICE =~ ^(auto|10|7)$ ]] || die "--rocm must be 10, 7 or auto (got '$ROCM_CHOICE')."
  [[ $DMABUF_VERBS =~ ^[01]$ ]] || die "--dmabuf-verbs must be 0 or 1 (got '$DMABUF_VERBS')."
  [[ $HTTP_HOST =~ ^[A-Za-z0-9._:-]+$ ]] || die "--host must be a hostname or IP address (got '$HTTP_HOST')."
  [[ $HTTP_PORT =~ ^[0-9]+$ ]] && (( HTTP_PORT >= 1 && HTTP_PORT <= 65535 )) ||
    die "--port must be a number between 1 and 65535 (got '$HTTP_PORT')."
  [[ -z $JOBS || $JOBS =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive number (got '$JOBS')."
  [[ -z $MAX_CONTEXT || $MAX_CONTEXT =~ ^[1-9][0-9]*$ ]] || die "--max-context must be a positive number."
  [[ -z $PEER || $PEER =~ ^[A-Za-z0-9._:-]+$ ]] || die "--peer must be a hostname or IP address (got '$PEER')."
  [[ -z $TBV0_ADDR || $TBV0_ADDR =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/[0-9]+$ ]] ||
    die "--tbv0-addr must look like 10.77.0.1/24 (got '$TBV0_ADDR')."
  for list in "$ONLY" "$SKIP"; do
    [[ -n $list ]] || continue
    IFS=, read -ra parts <<<"$list"
    for p in "${parts[@]}"; do
      [[ $p =~ ^(rocm|gpu-access|gtt|build|model|rdma|rdma-test|service)$ ]] ||
        die "unknown step '$p' in --only/--skip." "valid steps: rocm, gpu-access, gtt, build, model, rdma, rdma-test, service"
    done
  done
  for p in "$MODEL_DIR" "$PREFIX" "$SRC_DIR" "$DONNERKEULE_DIR"; do
    [[ $p != *$'\n'* && $p != *$'\r'* ]] || die "directory paths must not contain newlines."
  done
  MODEL_DIR=$(abs_path "$MODEL_DIR")
  PREFIX=$(abs_path "$PREFIX")
  SRC_DIR=$(abs_path "$SRC_DIR")
  DONNERKEULE_DIR=$(abs_path "$DONNERKEULE_DIR")
  return 0
}

# ----------------------------------------------------------------------------------------
# Source checkout (git clone vs. curl | bash)
# ----------------------------------------------------------------------------------------

script_dir() {
  local s=${BASH_SOURCE[0]:-}
  [[ -n $s && -f $s ]] || return 1
  (cd "$(dirname "$s")" && pwd)
}

is_spule_tree() { [[ -f $1/CMakePresets.json && -f $1/app/Cargo.toml && -f $1/core/include/spule_api.h ]]; }

ensure_source() {
  local here=""
  here=$(script_dir || true)
  if [[ -z $SRC_DIR && -n $here ]] && is_spule_tree "$here"; then
    SRC_DIR=$here
  fi
  if [[ -n $SRC_DIR ]] && is_spule_tree "$SRC_DIR"; then return 0; fi

  # Run through curl (or --src points to an empty place): clone, then continue with that copy.
  if [[ -z $SRC_DIR ]]; then
    SRC_DIR="$HOME/.local/src/spule"
    # The clone of an earlier run: bring it up to date and continue with it.
    if is_spule_tree "$SRC_DIR"; then
      step "Getting the spule source"
      update_source
      reexec_from_source
      return 0
    fi
  fi
  step "Getting the spule source"
  info "No spule checkout next to this script; using $SRC_DIR"
  if [[ -e $SRC_DIR ]]; then
    die "$SRC_DIR exists but is not a spule checkout." "move it away or pass --src DIR."
  fi
  if ! command -v git >/dev/null 2>&1; then
    apt_install "git for cloning" git ca-certificates || die "git is needed to download spule."
  fi
  confirm "Clone $SPULE_GIT_URL to $SRC_DIR?" || die "no source checkout." "clone it yourself and run its install.sh."
  run git clone "$SPULE_GIT_URL" "$SRC_DIR"
  if (( DRY_RUN )); then
    info "(dry run: would continue with $SRC_DIR/install.sh)"
    exit 0
  fi
  is_spule_tree "$SRC_DIR" || die "$SRC_DIR does not look like a spule checkout."
  reexec_from_source
}

update_source() {
  # Fast-forwards the existing clone. Local changes or another branch are left as they are.
  info "Using the existing checkout in $SRC_DIR"
  if ! command -v git >/dev/null 2>&1 || [[ ! -e $SRC_DIR/.git ]]; then
    warn "$SRC_DIR is not a git clone (or git is missing): building it as it is, without an update"
  elif [[ -n "$(git -C "$SRC_DIR" status --porcelain --untracked-files=no 2>/dev/null || true)" ]]; then
    warn "$SRC_DIR has local changes: building it as it is, without an update"
  elif confirm "Update it to the latest version (git pull --ff-only)?"; then
    try_run git -C "$SRC_DIR" pull --ff-only ||
      warn "the update of $SRC_DIR failed (see above): building it as it is"
  fi
}

reexec_from_source() {
  # The installer and the source it builds must be the same version.
  if [[ -z ${SPULE_INSTALL_REEXEC:-} ]]; then
    info "Continuing with the installer from $SRC_DIR."
    rm -rf "$TMP"
    SPULE_INSTALL_REEXEC=1 exec bash "$SRC_DIR/install.sh" --src "$SRC_DIR" "${ORIG_ARGS[@]}"
  fi
}

# ----------------------------------------------------------------------------------------
# Preflight: what kind of machine is this?
# ----------------------------------------------------------------------------------------

OS_ID="" OS_VER="" OS_NAME="" KVER="" MEM_GIB=0 VRAM_GIB=0 PHYS_GIB=0 GTT_GIB=0 NPROC=1

read_os() {
  local f="$ROOT/etc/os-release" line
  [[ -r $f ]] || die "cannot read /etc/os-release." "this installer supports Ubuntu 24.04 and 26.04."
  while IFS= read -r line; do
    case $line in
      ID=*) OS_ID=${line#ID=}; OS_ID=${OS_ID//\"/} ;;
      VERSION_ID=*) OS_VER=${line#VERSION_ID=}; OS_VER=${OS_VER//\"/} ;;
      PRETTY_NAME=*) OS_NAME=${line#PRETTY_NAME=}; OS_NAME=${OS_NAME//\"/} ;;
    esac
  done <"$f"
}

read_memory() {
  local kb vram=0 gtt=0 f dev_dir fallback=""
  kb=$(awk '/^MemTotal:/ { print $2 }' "$ROOT/proc/meminfo" 2>/dev/null || echo 0)
  MEM_GIB=$(( kb / 1048576 ))
  for f in "$ROOT"/sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r $f ]] || continue
    [[ -z $fallback ]] && fallback=$f
    dev_dir=$(dirname "$f")
    if [[ "$(cat "$dev_dir/vendor" 2>/dev/null || true)" == "0x1002" && "$(cat "$dev_dir/device" 2>/dev/null || true)" == "0x1586" ]]; then
      fallback=$f
      break
    fi
  done
  if [[ -n $fallback ]]; then
    vram=$(<"$fallback")
    gtt=$(cat "${fallback%vram_total}gtt_total" 2>/dev/null || echo 0)
  fi
  VRAM_GIB=$(( vram / 1073741824 ))
  GTT_GIB=$(( gtt / 1073741824 ))
  # Strix Halo boards come with 32/64/96/128 GB; MemTotal is a bit lower than the RAM.
  PHYS_GIB=$(( MEM_GIB + VRAM_GIB ))
}

detect_gpu() {
  # 0 = gfx1151 found via KFD, 1 = Strix Halo PCI device without KFD, 2 = not found
  local f
  for f in "$ROOT"/sys/class/kfd/kfd/topology/nodes/*/properties; do
    [[ -r $f ]] || continue
    if grep -q "^gfx_target_version $GFX_TARGET_VERSION\$" "$f" 2>/dev/null; then return 0; fi
  done
  if command -v lspci >/dev/null 2>&1 && grep -qi "\[$PCI_ID_STRIX_HALO\]" <<<"$(lspci -nn 2>/dev/null || true)"; then
    return 1
  fi
  return 2
}

preflight() {
  step "Checking this machine"
  [[ "$(uname -m)" == x86_64 ]] || die "spule needs an x86-64 machine (AMD Strix Halo)."

  read_os
  case "$OS_ID:$OS_VER" in
    ubuntu:26.04|ubuntu:24.04) ok "$OS_NAME" ;;
    *)
      if (( ALLOW_UNSUPPORTED )); then
        warn "$OS_NAME is not tested; continuing because of --allow-unsupported"
      else
        die "this installer supports Ubuntu 24.04 and 26.04; this machine runs ${OS_NAME:-an unknown system}." \
            "use Ubuntu 26.04 (recommended), or pass --allow-unsupported and expect manual work (see README.md)."
      fi
      ;;
  esac

  KVER=$(uname -r)
  local gpu=0
  detect_gpu || gpu=$?
  case $gpu in
    0) ok "GPU: AMD Strix Halo (gfx1151)" ;;
    1) warn "Strix Halo GPU found, but the amdgpu/KFD driver is not active (no gfx1151 in /sys/class/kfd)"
       info "Kernel $KVER. Strix Halo needs Linux $MIN_KERNEL_GPU or newer with the amdgpu driver."
       ;;
    *) die "no AMD Strix Halo GPU (gfx1151) found." \
           "spule only runs on Strix Halo (Ryzen AI Max+ 3xx / Radeon 8050S/8060S). 'lspci -nn' should list [$PCI_ID_STRIX_HALO]." ;;
  esac
  if ver_ge "$(kernel_mm)" "$MIN_KERNEL_GPU"; then
    ok "kernel $KVER"
  else
    warn "kernel $KVER is older than $MIN_KERNEL_GPU; Strix Halo needs a newer kernel"
    manual "install a newer kernel (Ubuntu 24.04: sudo apt install linux-generic-hwe-24.04) and reboot"
  fi
  [[ -e "$ROOT/dev/kfd" ]] || warn "/dev/kfd is missing: the GPU compute driver is not loaded"

  read_memory
  NPROC=$(nproc 2>/dev/null || echo 2)
  info "RAM: ${MEM_GIB} GiB usable + ${VRAM_GIB} GiB reserved as VRAM by the BIOS; GPU memory (GTT): ${GTT_GIB} GiB; ${NPROC} CPU threads"
  if (( VRAM_GIB > 4 )); then
    warn "the BIOS reserves ${VRAM_GIB} GiB as VRAM. spule is tested with a small reservation and a large GTT."
    manual "set the BIOS option for the GPU memory (\"UMA Frame Buffer Size\" / \"iGPU memory\") to its minimum (0.5-2 GB)"
  fi
  if [[ -z $JOBS ]]; then
    JOBS=$(( NPROC / 2 ))
    (( JOBS < 1 )) && JOBS=1
    (( JOBS > 8 )) && JOBS=8
  fi
  return 0
}

choose_role() {
  step "How do you want to run spule?"
  if [[ -z $ROLE ]] && (( ASSUME_YES && ! DRY_RUN )); then
    die "--yes needs the setup as well: which machine is this?" \
        "add --role single (one machine), --role leader (TP=2 node 1, with --peer) or --role worker (TP=2 node 2)."
  fi
  if [[ -z $ROLE ]]; then
    local def=1 c
    (( PHYS_GIB < 120 )) && def=2
    ask_choice c "Setup" "$def" \
      "One machine (TP=1; needs 128 GB RAM)" \
      "Two machines over USB4 RDMA (TP=2), this is node 1 (leader, serves HTTP)" \
      "Two machines over USB4 RDMA (TP=2), this is node 2 (worker)"
    case $c in 1) ROLE=single ;; 2) ROLE=leader ;; 3) ROLE=worker ;; esac
  fi
  (( CONF_LOADED )) && [[ -z ${CLI_SET[ROLE]:-} ]] && info "(answers saved in $CONF_FILE are reused; delete it to start over)"
  case $ROLE in
    single) ok "one machine (TP=1)" ;;
    leader) ok "TP=2, node 1 (leader)" ;;
    worker) ok "TP=2, node 2 (worker)" ;;
  esac

  if [[ $ROLE == single ]] && (( PHYS_GIB < 120 )); then
    die "one machine (TP=1) needs 128 GB RAM for NemoChonk-Nano (49 GiB weights + caches); this machine has about ${PHYS_GIB} GiB." \
        "use two Strix Halo machines over USB4 (TP=2, 25.5 GiB weights per node): ./install.sh --role leader on node 1, --role worker on node 2."
  fi
  if [[ $ROLE != single ]] && (( PHYS_GIB < 56 )); then
    die "TP=2 needs at least 64 GB RAM per node; this machine has about ${PHYS_GIB} GiB."
  fi
}

# ----------------------------------------------------------------------------------------
# Step: ROCm
# ----------------------------------------------------------------------------------------

PRESET="" ROCM_PATH_SEL=""

rocm_ok() {
  [[ -x "$ROOT$1/lib/llvm/bin/clang++" && -e "$ROOT$1/lib/libamdhip64.so" && -d "$ROOT$1/lib/cmake/hip" ]] || return 1
  if [[ -z $ROOT ]]; then
    "$1/lib/llvm/bin/clang++" --version >/dev/null 2>&1 || return 1
  fi
  return 0
}

select_rocm() {
  local want=$ROCM_CHOICE
  if [[ $want == auto ]]; then
    if [[ $OS_VER == 26.04 ]]; then
      want=10
    elif [[ $OS_VER == 24.04 ]]; then
      want=7
    elif rocm_ok "$ROCM10_PREFIX"; then
      want=10
    elif rocm_ok "$ROCM7_PREFIX"; then
      want=7
    else
      want=10
    fi
  fi
  if [[ $want == 10 ]]; then PRESET=rocm10 ROCM_PATH_SEL=$ROCM10_PREFIX; else PRESET=rocm7 ROCM_PATH_SEL=$ROCM7_PREFIX; fi
  ROCM_CHOICE=$want
}

install_rocm_key() {
  local key="$ROOT/etc/apt/keyrings/rocm.gpg" fpr
  if [[ -s $key ]]; then ok "AMD repository key present (/etc/apt/keyrings/rocm.gpg)"; return 0; fi
  apt_install "download and verify the AMD key" curl ca-certificates gnupg || return 1
  show_cmd "curl -fsSL $ROCM_KEY_URL | gpg --dearmor"
  if (( ! DRY_RUN )); then
    curl -fsSL --retry 3 "$ROCM_KEY_URL" | gpg --dearmor >"$TMP/rocm.gpg" ||
      die "could not download the AMD ROCm key from $ROCM_KEY_URL." "check the internet connection and re-run."
    fpr=$(gpg --show-keys --with-colons "$TMP/rocm.gpg" 2>/dev/null |
      awk -F: '$1 == "pub" { pubs++ } $1 == "fpr" && pubs == 1 && !f { f = $10 } END { if (pubs == 1) print f }' || true)
    [[ $fpr == "$ROCM_KEY_FPR" ]] ||
      die "the downloaded AMD key has fingerprint '${fpr:-invalid or multiple keys}', expected $ROCM_KEY_FPR." "do not continue; report this at https://github.com/spule-dev/spule/issues"
    ok "AMD key fingerprint $fpr"
  fi
  as_root install -D -m 644 "$TMP/rocm.gpg" "$key"
}

phase_rocm() {
  step "ROCm"
  select_rocm
  if rocm_ok "$ROCM_PATH_SEL"; then
    ok "ROCm found at $ROCM_PATH_SEL (CMake preset $PRESET)"
    return 0
  fi
  if [[ $ROCM_CHOICE == 10 && $OS_VER != 26.04 ]]; then
    die "ROCm 10.1 packages are only set up here for Ubuntu 26.04; this is $OS_NAME." "use --rocm 7 on Ubuntu 24.04."
  fi
  if [[ $ROCM_CHOICE == 7 && $OS_VER != 24.04 ]]; then
    die "ROCm 7.2.4 is only set up here for Ubuntu 24.04; this is $OS_NAME." "use the default (--rocm 10) on Ubuntu 26.04."
  fi

  local list pkgs codename
  if [[ $ROCM_CHOICE == 10 ]]; then
    codename=resolute
    list="/etc/apt/sources.list.d/rocmradeon.list"
    pkgs=("${ROCM10_PACKAGES[@]}")
    info "ROCm 10.1 is not installed. It provides the HIP compiler and runtime spule is built with."
    info "The installer will:"
    info "  1. add AMD's signing key to /etc/apt/keyrings/rocm.gpg (fingerprint checked)"
    info "  2. add the repository repo.radeon.com/rocmradeon/apt/$ROCM10_REPO_VERSION ($codename) to $list"
    info "  3. apt install ${pkgs[*]}  (about 3 GB download, installs to $ROCM10_PREFIX)"
  else
    codename=noble
    list="/etc/apt/sources.list.d/rocm.list"
    pkgs=("${ROCM7_PACKAGES[@]}")
    info "ROCm 7.2.4 is not installed. It provides the HIP compiler and runtime spule is built with."
    info "The installer will:"
    info "  1. add AMD's signing key to /etc/apt/keyrings/rocm.gpg (fingerprint checked)"
    info "  2. add repo.radeon.com/rocm/apt/7.2.4 and graphics/7.2.4 ($codename) to $list,"
    info "     with an apt pin that prefers AMD's packages"
    info "  3. apt install ${pkgs[*]}  (several GB download, installs to $ROCM7_PREFIX)"
  fi
  info "No kernel driver is installed: the amdgpu driver of the Ubuntu kernel is used."
  if ! confirm "Install ROCm now (uses sudo)?"; then
    manual "install ROCm ($ROCM_PATH_SEL), then re-run ./install.sh"
    return 0
  fi
  install_rocm_key || return 0
  if [[ $ROCM_CHOICE == 10 ]]; then
    put_file root "$list" 644 <<EOF
# ROCm 10.1 for spule (added by spule install.sh)
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocmradeon/apt/$ROCM10_REPO_VERSION $codename main
EOF
  else
    put_file root "$list" 644 <<EOF
# ROCm 7.2.4 for spule (added by spule install.sh)
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 $codename main
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/graphics/7.2.4/ubuntu $codename main
EOF
    put_file root /etc/apt/preferences.d/repo-radeon-pin-600 644 <<'EOF'
# Added by spule install.sh
Package: *
Pin: release o=repo.radeon.com
Pin-Priority: 600
EOF
  fi
  apt_update 1
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "${pkgs[@]}"
  if (( ! DRY_RUN )); then
    rocm_ok "$ROCM_PATH_SEL" ||
      die "ROCm packages are installed, but $ROCM_PATH_SEL/lib/llvm/bin/clang++ or libamdhip64.so is missing." \
          "check 'apt policy ${pkgs[0]}' and the output above; then re-run."
    note_done "installed ROCm at $ROCM_PATH_SEL"
    ok "ROCm installed at $ROCM_PATH_SEL"
  fi
}

# ----------------------------------------------------------------------------------------
# Step: GPU access (render/video groups)
# ----------------------------------------------------------------------------------------

NEED_RELOGIN=0

phase_gpu_access() {
  step "GPU access"
  local user groups_now groups_db missing=()
  user=$(id -un)
  groups_now=" $(id -nG) "
  groups_db=" $(id -nG "$user" 2>/dev/null || true) "
  for g in render video; do
    [[ $groups_now == *" $g "* ]] || missing+=("$g")
  done
  if (( ${#missing[@]} == 0 )); then ok "$user is in the render and video groups (/dev/kfd)"; return 0; fi
  local need_add=()
  for g in "${missing[@]}"; do [[ $groups_db == *" $g "* ]] || need_add+=("$g"); done
  if (( ${#need_add[@]} > 0 )); then
    info "ROCm programs need the groups render and video to open /dev/kfd and /dev/dri."
    if confirm "Add $user to ${need_add[*]} (uses sudo)?"; then
      as_root usermod -aG "$(IFS=,; echo "${need_add[*]}")" "$user"
      (( DRY_RUN )) || note_done "added $user to ${need_add[*]}"
    else
      manual "sudo usermod -aG render,video $user, then log out and in again"
      return 0
    fi
  fi
  NEED_RELOGIN=1
  if (( DRY_RUN )); then
    info "(logging out and back in will be needed for the new group membership: ${missing[*]})"
  else
    manual "log out and back in (or reboot) so the new group membership (${missing[*]}) takes effect"
  fi
}

# ----------------------------------------------------------------------------------------
# Step: GTT size (kernel command line)
# ----------------------------------------------------------------------------------------

NEED_REBOOT=0

phase_gtt() {
  step "GPU memory limit (GTT)"
  local cmdline target_gib gtt_mib pages params dropin="/etc/default/grub.d/90-spule-gtt.cfg"
  cmdline=$(cat "$ROOT/proc/cmdline" 2>/dev/null || true)
  # When BIOS carves out > 4 GiB as static VRAM, compute from PHYS_GIB (assuming the user
  # lowers the BIOS carveout to ~1 GiB) so we never bake a crippled GTT cap into GRUB.
  if (( VRAM_GIB > 4 )); then
    target_gib=$(( PHYS_GIB - 5 ))
  else
    target_gib=$(( MEM_GIB - 4 ))
  fi
  (( target_gib < 8 )) && target_gib=8
  gtt_mib=$(( target_gib * 1024 ))
  pages=$(( gtt_mib * 256 ))
  params="amdgpu.gttsize=$gtt_mib ttm.pages_limit=$pages ttm.page_pool_size=$pages"
  ver_ge "$(kernel_mm)" "7.0" && params+=" kho=off"

  local cur_pages=0
  if [[ $cmdline =~ ttm\.pages_limit=([0-9]+) ]]; then cur_pages=${BASH_REMATCH[1]}; fi
  if (( cur_pages > 0 )) && (( GTT_GIB >= target_gib - 4 || (GTT_GIB == 0 && cur_pages * 10 >= pages * 9) )); then
    ok "kernel command line already sets ttm.pages_limit (GTT now ${GTT_GIB} GiB)"
    return 0
  fi
  if (( cur_pages > 0 )); then
    warn "kernel command line sets ttm.pages_limit=$cur_pages (GTT ${GTT_GIB} GiB), which is below the ${target_gib} GiB target"
  fi
  local grub_cfg="$ROOT/boot/grub/grub.cfg"
  if [[ -f "$ROOT$dropin" ]] && grep -q "ttm.pages_limit=$pages" "$ROOT$dropin"; then
    if [[ ! -f $grub_cfg ]] || grep -q "ttm.pages_limit=$pages" "$grub_cfg"; then
      ok "$dropin is in place; it takes effect after a reboot"
      NEED_REBOOT=1
      if (( DRY_RUN )); then
        info "(a reboot is needed so the GTT setting from $dropin takes effect)"
      else
        manual "reboot so the GTT setting from $dropin takes effect"
      fi
      return 0
    fi
    warn "$dropin exists, but /boot/grub/grub.cfg does not include it yet (previous update-grub failed?)"
  fi
  info "By default Linux lets the GPU use only about half of the RAM (now ${GTT_GIB} GiB)."
  info "spule needs more: the installer can add '$params'"
  info "(${target_gib} GiB) to the kernel command line through $dropin and run update-grub."
  if ! command -v update-grub >/dev/null 2>&1 || [[ ! -d "$ROOT/etc/default/grub.d" ]]; then
    warn "GRUB was not found (systemd-boot or another boot loader?)"
    manual "add '$params' to the kernel command line of your boot loader and reboot"
    return 0
  fi
  if ! confirm "Add the GTT setting to GRUB (uses sudo, needs a reboot)?"; then
    manual "add '$params' to GRUB_CMDLINE_LINUX_DEFAULT, run sudo update-grub, reboot"
    return 0
  fi
  put_file root "$dropin" 644 <<EOF
# Added by spule install.sh: let the Strix Halo GPU use ${target_gib} GiB of the RAM (GTT).
GRUB_CMDLINE_LINUX_DEFAULT="\$GRUB_CMDLINE_LINUX_DEFAULT $params"
EOF
  as_root update-grub
  NEED_REBOOT=1
  if (( DRY_RUN )); then
    info "(a reboot will be needed so the new GTT size (${target_gib} GiB) takes effect)"
  else
    manual "reboot so the new GTT size (${target_gib} GiB) takes effect"
  fi
}

# ----------------------------------------------------------------------------------------
# Step: build and install spule
# ----------------------------------------------------------------------------------------

BIN=""
BIN_CHANGED=0
CARGO=""
RUSTUP=""

find_cargo() {
  if command -v cargo >/dev/null 2>&1; then CARGO=$(command -v cargo)
  elif [[ -x $HOME/.cargo/bin/cargo ]]; then CARGO=$HOME/.cargo/bin/cargo
  else CARGO=""
  fi
}

find_rustup() {
  if [[ -n $CARGO && -x "$(dirname "$CARGO")/rustup" ]]; then RUSTUP="$(dirname "$CARGO")/rustup"
  elif command -v rustup >/dev/null 2>&1; then RUSTUP=$(command -v rustup)
  elif [[ -x $HOME/.cargo/bin/rustup ]]; then RUSTUP=$HOME/.cargo/bin/rustup
  else RUSTUP=""
  fi
}

rust_version() { "$CARGO" --version 2>/dev/null | awk '{ print $2 }'; }

ensure_rust() {
  find_cargo
  find_rustup
  local rv=""
  [[ -n $CARGO ]] && rv=$(rust_version)
  if [[ -n $CARGO && -n $rv ]] && ver_ge "$rv" "$MIN_RUST"; then
    ok "Rust $rv ($CARGO)"
    return 0
  fi
  if [[ -n $RUSTUP ]]; then
    if [[ -z $rv ]]; then
      info "rustup is installed, but no default Rust toolchain is configured yet."
      confirm "Install and select the stable Rust toolchain with rustup?" ||
        { manual "rustup toolchain install stable --profile minimal && rustup default stable"; return 1; }
      run "$RUSTUP" toolchain install stable --profile minimal
      run "$RUSTUP" default stable
    else
      info "Rust $rv is older than $MIN_RUST."
      confirm "Update the stable toolchain with rustup?" || { manual "rustup update stable"; return 1; }
      run "$RUSTUP" update stable
    fi
    find_cargo
    [[ -n $CARGO ]] || CARGO=cargo
    return 0
  fi
  if [[ -n $CARGO ]]; then
    die "Rust ${rv:-unknown} from $CARGO is older than $MIN_RUST, and rustup is not installed." \
        "remove the distribution's cargo/rustc (sudo apt remove cargo rustc) and re-run; the installer then sets up rustup."
  fi
  info "Rust is not installed. The installer uses Ubuntu's rustup package and installs the stable toolchain"
  info "into ~/.rustup and ~/.cargo (about 300 MB download, no sudo needed for the toolchain)."
  apt_install "Rust toolchain manager" rustup || return 1
  find_rustup
  run "${RUSTUP:-rustup}" toolchain install stable --profile minimal
  run "${RUSTUP:-rustup}" default stable
  find_cargo
  [[ -n $CARGO ]] || CARGO=cargo
}

phase_build() {
  step "Building spule"
  select_rocm
  if ! rocm_ok "$ROCM_PATH_SEL" && (( ! DRY_RUN )); then
    warn "ROCm is missing at $ROCM_PATH_SEL: build skipped"
    manual "install ROCm (./install.sh --only rocm), then build: ./install.sh --only build"
    return 0
  fi
  apt_install "build tools" build-essential cmake ninja-build pkg-config git curl ca-certificates \
    libibverbs-dev python3 || die "the build tools are needed to build spule."
  local cmv
  cmv=$(cmake --version 2>/dev/null | awk 'NR == 1 { print $3 }' || true)
  if [[ -n $cmv ]] && ! ver_ge "$cmv" "$MIN_CMAKE"; then
    die "CMake $cmv is too old (need $MIN_CMAKE)." "install a newer CMake (e.g. sudo snap install cmake --classic) and re-run."
  fi
  ensure_rust || die "Rust is needed to build spule."

  LOG_DIR=${LOG_DIR:-$TMP}
  info "Building core/ with CMake preset $PRESET and $JOBS parallel jobs (the first build takes a while)."
  local cmake_extra=()
  local cache="$SRC_DIR/build/$PRESET/CMakeCache.txt"
  if [[ -f $cache ]] && grep -qE '^_spule_ibverbs_(include_dir|library):.*-NOTFOUND$' "$cache"; then
    cmake_extra=(-U _spule_ibverbs_include_dir -U _spule_ibverbs_library)
  fi
  run_logged -C "$SRC_DIR" "cmake-configure" cmake --preset "$PRESET" "${cmake_extra[@]}" ||
    die "CMake configure failed." "see the log above; a common cause is an incomplete ROCm install (./install.sh --only rocm)."
  run_logged -C "$SRC_DIR" "cmake-build" cmake --build --preset "$PRESET" -j "$JOBS" ||
    die "building core/ failed." "see the log above. If the machine ran out of memory, retry with --jobs 2."
  info "Building app/ (Rust) ..."
  run_logged -C "$SRC_DIR" "cargo-build" env "SPULE_CORE_BUILD_DIR=$SRC_DIR/build/$PRESET" "ROCM_PATH=$ROCM_PATH_SEL" \
      "${CARGO:-cargo}" build --manifest-path app/Cargo.toml --release -j "$JOBS" ||
    die "building app/ failed." "see the log above. 'rustup update stable' helps if the Rust version is too old."
  (( DRY_RUN )) || note_done "built spule ($PRESET)"

  BIN="$PREFIX/bin/spule"
  local built="$SRC_DIR/app/target/release/spule"
  if [[ -f $BIN ]] && cmp -s "$built" "$BIN"; then
    ok "$BIN is up to date"
  else
    run install -D -m 755 "$built" "$BIN"
    BIN_CHANGED=1
    (( DRY_RUN )) || note_done "installed $BIN"
  fi

  if (( ! DRY_RUN )); then
    local rp
    rp=$(readelf -d "$BIN" 2>/dev/null | awk '/RUNPATH|RPATH/ { print $NF }' || true)
    [[ $rp == *"$ROCM_PATH_SEL/lib"* ]] ||
      die "$BIN has no RUNPATH to $ROCM_PATH_SEL/lib (found: ${rp:-none})." "rebuild: rm -rf app/target and re-run ./install.sh --only build"
    if grep -q "libamdhip64.*not found" <<<"$(env -u LD_LIBRARY_PATH ldd "$BIN" 2>&1 || true)"; then
      die "$BIN cannot find libamdhip64.so without LD_LIBRARY_PATH." "check that $ROCM_PATH_SEL/lib/libamdhip64.so exists."
    fi
    ok "libamdhip64 is found through the RUNPATH ($ROCM_PATH_SEL/lib), no LD_LIBRARY_PATH needed"
  fi
  case ":$PATH:" in
    *":$PREFIX/bin:"*) ;;
    *) info "$PREFIX/bin is not in your PATH yet. Ubuntu adds ~/.local/bin at the next login;"
       info "until then call $BIN directly." ;;
  esac

  info "GPU self-test:"
  if (( DRY_RUN )); then
    show_cmd "env -u LD_LIBRARY_PATH $BIN inspect --hip-selftest"
  elif (( NEED_RELOGIN )); then
    if sg render -c "env -u LD_LIBRARY_PATH $(quote_cmd "$BIN") inspect --hip-selftest"; then
      ok "HIP self-test passed"
    else
      warn "the HIP self-test failed; it may only work after you log in again (new groups)"
      manual "after logging in again: spule inspect --hip-selftest"
    fi
  elif env -u LD_LIBRARY_PATH "$BIN" inspect --hip-selftest; then
    ok "HIP self-test passed"
  else
    die "the HIP self-test failed." \
        "check 'ls -l /dev/kfd' (group render), that this is gfx1151, and the GTT setting (reboot after the gtt step)."
  fi
}

# ----------------------------------------------------------------------------------------
# Step: model download
# ----------------------------------------------------------------------------------------

default_model_dir() { printf '%s' "$HOME/models/${MODEL_REPO#*/}-$MODEL_REV"; }

model_dir_ready() {
  local d=$1 s
  [[ -f $d/config.json && -f $d/tokenizer.json ]] || return 1
  for s in "$d"/*.safetensors; do [[ -f $s ]] && return 0; done
  return 1
}

hf_curl() {
  local auth=()
  if [[ -n ${HF_TOKEN:-} ]]; then
    local cfg="$TMP/hf-auth.cfg"
    ( umask 077; printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" >"$cfg" )
    auth=(-K "$cfg")
  fi
  curl -fL --retry 5 --retry-delay 5 "${auth[@]}" "$@"
}

model_manifest() {
  # prints "size<TAB>sha256-or-dash<TAB>path" for every file of the model revision
  local api="https://huggingface.co/api/models/$MODEL_REPO/tree/$MODEL_REV?recursive=true"
  hf_curl -sS "$api" | python3 -I -c '
import json, sys
for e in json.load(sys.stdin):
    if e.get("type") != "file":
        continue
    lfs = e.get("lfs") or {}
    print("%d\t%s\t%s" % (int(e.get("size", 0)), lfs.get("oid") or "-", e["path"]))
'
}

phase_model() {
  step "Model: NemoChonk-Nano-95B-A7B EXL3 ($MODEL_REV)"
  [[ -n $MODEL_DIR ]] || ask_value MODEL_DIR "Download directory for the model (about ${MODEL_APPROX_GIB} GiB)" "$(default_model_dir)" required
  MODEL_DIR=$(abs_path "$MODEL_DIR")
  local marker="$MODEL_DIR/.spule-download-complete"
  if [[ -f $marker ]] && (( ! VERIFY_MODEL )) && grep -qx "$MODEL_REPO@$MODEL_REV" "$marker"; then
    ok "model complete in $MODEL_DIR (re-check with --verify-model)"
    return 0
  fi
  if (( DRY_RUN )); then
    info "would query the file list of $MODEL_REPO@$MODEL_REV from huggingface.co,"
    info "show the size (about ${MODEL_APPROX_GIB} GiB) and ask before downloading to $MODEL_DIR"
    return 0
  fi
  apt_install "model download" curl ca-certificates python3 coreutils || return 0

  local manifest
  if ! model_manifest >"$TMP/manifest"; then
    die "could not get the file list of $MODEL_REPO@$MODEL_REV from huggingface.co." \
        "check the internet connection. If you use a token, export HF_TOKEN=... and re-run."
  fi
  manifest=$(<"$TMP/manifest")
  [[ -n $manifest ]] || die "huggingface.co returned no files for $MODEL_REPO@$MODEL_REV."

  local total=0 todo=0 nfiles=0 size sha path have psize
  while IFS=$'\t' read -r size sha path; do
    [[ $path =~ ^[A-Za-z0-9._/-]+$ && $path != *..* && $path != /* ]] ||
      die "unexpected file name in the model listing: '$path'."
    total=$(( total + size )); nfiles=$(( nfiles + 1 ))
    have=$(stat -c %s "$MODEL_DIR/$path" 2>/dev/null || echo -1)
    if (( have != size )); then
      psize=$(stat -c %s "$MODEL_DIR/$path.part" 2>/dev/null || echo 0)
      if (( psize > 0 && psize <= size )); then
        todo=$(( todo + size - psize ))
      else
        todo=$(( todo + size ))
      fi
    fi
  done <<<"$manifest"

  # From here on the directory only counts as complete again after everything was checked.
  run rm -f "$marker"
  run mkdir -p "$MODEL_DIR"
  local avail
  avail=$(( $(df -Pk "$MODEL_DIR" | awk 'NR == 2 { print $4 }') * 1024 ))
  info "$nfiles files, $(gib "$total") GiB in total, $(gib "$todo") GiB still to download; free space: $(gib "$avail") GiB"
  if (( todo > 0 )); then
    (( avail > todo + 2147483648 )) ||
      die "not enough free space in $MODEL_DIR ($(gib "$avail") GiB free, $(gib "$todo") GiB needed + 2 GiB)." \
          "free some space or choose another disk: ./install.sh --only model --model-dir /path/on/bigger/disk"
    if ! confirm "Download $(gib "$todo") GiB from huggingface.co to $MODEL_DIR?"; then
      manual "download the model: ./install.sh --only model"
      return 0
    fi
  fi

  # Files whose SHA-256 was checked are listed in $verified, so a resumed run does not hash
  # 49 GiB again, and a file that failed the check is never taken as complete.
  local url dst verified="$MODEL_DIR/.spule-verified"
  (( VERIFY_MODEL )) && rm -f "$verified"
  touch "$verified"
  while IFS=$'\t' read -r size sha path; do
    dst="$MODEL_DIR/$path"
    have=$(stat -c %s "$dst" 2>/dev/null || echo -1)
    if (( have == size )); then
      [[ $sha == - ]] && continue
      grep -qxF "$sha  $path" "$verified" && continue
      info "checking SHA-256 of $path"
      if [[ "$(sha256sum "$dst" | awk '{ print $1 }')" == "$sha" ]]; then
        printf '%s  %s\n' "$sha" "$path" >>"$verified"
        continue
      fi
      warn "$path is corrupted (SHA-256 mismatch); downloading it again"
      rm -f "$dst"
    fi
    url="https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$path"
    mkdir -p "$(dirname "$dst")"
    local part_size=-1
    if [[ -f $dst.part ]]; then
      part_size=$(stat -c %s "$dst.part" 2>/dev/null || echo -1)
      if (( part_size > size )); then
        rm -f "$dst.part"
        part_size=-1
      fi
    fi
    if (( part_size != size )); then
      info "downloading $path ($(gib "$size") GiB)"
      hf_curl -C - --progress-bar -o "$dst.part" "$url" ||
        die "download of $path failed." "re-run ./install.sh --only model; it resumes where it stopped."
    else
      info "resuming verification of completed download $path"
    fi
    (( $(stat -c %s "$dst.part") == size )) || {
      rm -f "$dst.part"
      die "$path has the wrong size after the download." "re-run ./install.sh --only model."
    }
    if [[ $sha != - ]]; then
      info "checking SHA-256 of $path"
      [[ "$(sha256sum "$dst.part" | awk '{ print $1 }')" == "$sha" ]] || {
        rm -f "$dst.part"
        die "$path was corrupted during the download (SHA-256 mismatch); the broken file was deleted." \
            "re-run ./install.sh --only model to download it again."
      }
    fi
    mv -f "$dst.part" "$dst"
    [[ $sha == - ]] || printf '%s  %s\n' "$sha" "$path" >>"$verified"
  done <<<"$manifest"
  model_dir_ready "$MODEL_DIR" ||
    die "the download finished, but required model files (config.json, tokenizer.json, *.safetensors) are missing in $MODEL_DIR."
  printf '%s\n' "$MODEL_REPO@$MODEL_REV" >"$marker"
  note_done "model in $MODEL_DIR"
  ok "model complete in $MODEL_DIR"
}

# ----------------------------------------------------------------------------------------
# Step: TP=2 USB4 RDMA driver (donnerkeule)
# ----------------------------------------------------------------------------------------

RDMA_LIBDIR="/usr/lib/x86_64-linux-gnu/libibverbs"

kernel_guide() {
  manual "$(cat <<EOF
install Linux $MIN_KERNEL_RDMA or newer for TP=2 (this machine runs $KVER).
     The donnerkeule USB4 RDMA driver needs Linux >= $MIN_KERNEL_RDMA; Ubuntu 26.04 ships 7.0.
     1. Install a newer kernel, for example an Ubuntu mainline build of 7.2.x or newer from
        https://kernel.ubuntu.com/mainline/ (the linux-headers-*, linux-image-unsigned-* and
        linux-modules-* .deb files). Mainline kernels are unsigned: turn Secure Boot off first.
        Or build a kernel yourself (with the matching linux-headers for DKMS).
     2. Reboot into the new kernel and check: uname -r
     3. Run the installer again on both nodes: ./install.sh --role $ROLE
EOF
)"
}

dk_pkg_installed() {
  # dk_pkg_installed NAME -> DKMS package installed for $KVER
  grep -q "installed" <<<"$(dkms status -m "$1" -k "$KVER" 2>/dev/null || true)"
}

ringfix_present() {
  dk_pkg_installed thunderbolt-ringfix && return 0
  # A thunderbolt.ko from /lib/modules/*/updates or /extra (self-built/DKMS) counts as already patched.
  case "$(modinfo -n thunderbolt 2>/dev/null || true)" in
    */updates/*|*/extra/*) return 0 ;;
    *) return 1 ;;
  esac
}

ensure_donnerkeule_src() {
  DONNERKEULE_DIR=${DONNERKEULE_DIR:-$HOME/.local/src/donnerkeule}
  if [[ -f $DONNERKEULE_DIR/dkms.conf && -d $DONNERKEULE_DIR/packaging/rdma-core-patches ]]; then
    local head
    head=$(git -C "$DONNERKEULE_DIR" rev-parse HEAD 2>/dev/null || echo "no git")
    ok "donnerkeule source: $DONNERKEULE_DIR (${head:0:12})"
    if [[ $head != "$DONNERKEULE_PIN" ]]; then
      warn "donnerkeule checkout is at ${head:0:12} (installer is tested with ${DONNERKEULE_PIN:0:12}); continuing with this checkout"
    fi
    return 0
  fi
  [[ -e $DONNERKEULE_DIR ]] && die "$DONNERKEULE_DIR exists but is no donnerkeule checkout." "move it away or pass --donnerkeule-dir."
  info "The USB4 RDMA driver comes from donnerkeule (GPL-2.0, $DONNERKEULE_GIT_URL)."
  confirm "Clone donnerkeule ($DONNERKEULE_REF) to $DONNERKEULE_DIR?" || { manual "clone $DONNERKEULE_GIT_URL"; return 1; }
  if (( DRY_RUN )); then
    show_cmd "git clone --quiet $DONNERKEULE_GIT_URL $DONNERKEULE_DIR"
    show_cmd "git -C $DONNERKEULE_DIR -c advice.detachedHead=false checkout --quiet $DONNERKEULE_REF"
    return 0
  fi
  mkdir -p "$(dirname "$DONNERKEULE_DIR")"
  local stage="$DONNERKEULE_DIR.tmp.$$"
  rm -rf "$stage"
  if ! try_run git clone --quiet "$DONNERKEULE_GIT_URL" "$stage" ||
     ! try_run git -C "$stage" -c advice.detachedHead=false checkout --quiet "$DONNERKEULE_REF"; then
    rm -rf "$stage"
    die "could not clone donnerkeule ($DONNERKEULE_REF)." "check the internet connection and re-run."
  fi
  if [[ $DONNERKEULE_REF == "$DONNERKEULE_PIN" ]]; then
    local got_head
    got_head=$(git -C "$stage" rev-parse HEAD 2>/dev/null || true)
    if [[ $got_head != "$DONNERKEULE_PIN" ]]; then
      rm -rf "$stage"
      die "donnerkeule checkout HEAD '$got_head' does not match pinned commit $DONNERKEULE_PIN."
    fi
  fi
  mv "$stage" "$DONNERKEULE_DIR"
}

DRV_NEED=0
DRV_INSTALLED=0
DRV_ARGS=()

driver_plan() {
  # Decides whether donnerkeule's install-strix-halo.sh has to run, and with which flags.
  local mod board
  DRV_NEED=0
  DRV_ARGS=(--kver "$KVER")
  mod=$(modinfo -n thunderbolt_ibverbs 2>/dev/null || true)
  if [[ -n $mod ]]; then
    ok "thunderbolt_ibverbs is installed for $KVER ($mod)"
    dk_pkg_installed thunderbolt-ibverbs || info "(not managed by DKMS: after a kernel update, rebuild it yourself)"
  else
    DRV_NEED=1
  fi
  if (( RINGFIX )) && ! ringfix_present; then
    DRV_NEED=1
    info "patched thunderbolt.ko (donnerkeule ringfix: fixes ~75 ms stalls and a use-after-free) will be built"
  else
    (( RINGFIX )) && ok "patched thunderbolt.ko (ringfix) present"
    DRV_ARGS+=(--no-ringfix)
  fi
  board=$(cat "$ROOT/sys/class/dmi/id/board_name" 2>/dev/null || true)
  local h2h_ok=0
  if (( H2H )); then
    if [[ $board != AXB35-02 ]]; then
      warn "--h2h is only for the Sixunited AXB35-02 board (this board: '${board:-unknown}'); skipped"
    elif confirm_danger "USB4 H2H sends a message to the SMU firmware. A wrong message can hang the machine until a power cycle. A BIOS update to 1.10 or newer gives the same speed without this module."; then
      h2h_ok=1
      DRV_NEED=1
    fi
  fi
  (( h2h_ok )) || DRV_ARGS+=(--no-h2h)
  if [[ $board == AXB35-02 ]] && (( ! h2h_ok )); then
    info "Sixunited AXB35-02: with a BIOS older than 1.10 each USB4 path is capped at ~10 Gb/s (update the BIOS, or see --h2h)."
  fi
  return 0
}

install_driver_dkms() {
  local args=("${DRV_ARGS[@]}")
  info "Building the driver with DKMS (donnerkeule tools/install-strix-halo.sh ${args[*]})."
  info "DKMS rebuilds thunderbolt_ibverbs after kernel updates (thunderbolt-ringfix is tied to the exact kernel version)."
  confirm "Build and install the USB4 RDMA driver (uses sudo)?" || { manual "sudo $DONNERKEULE_DIR/tools/install-strix-halo.sh ${args[*]}"; return 1; }
  LOG_DIR=${LOG_DIR:-$TMP}
  show_cmd "sudo $DONNERKEULE_DIR/tools/install-strix-halo.sh ${args[*]}"
  if (( ! DRY_RUN )); then
    sudo_prepare
    # shellcheck disable=SC2024  # the log belongs to the user, only the script runs as root
    if ! sudo "$DONNERKEULE_DIR/tools/install-strix-halo.sh" "${args[@]}" >"$LOG_DIR/donnerkeule-dkms.log" 2>&1; then
      tail -n 40 "$LOG_DIR/donnerkeule-dkms.log" | sed 's/^/   | /' >&2
      die "the donnerkeule driver build failed (log: $LOG_DIR/donnerkeule-dkms.log)." \
          "check that linux-headers-$KVER is installed and that the kernel is $MIN_KERNEL_RDMA or newer."
    fi
    note_done "installed thunderbolt_ibverbs (DKMS)"
  fi
  # install-strix-halo.sh loads nothing: the patched thunderbolt.ko, the new module and the
  # thunderbolt_net blacklist take effect at the next boot.
  DRV_INSTALLED=1
  NEED_REBOOT=1
  if (( DRY_RUN )); then
    info "(a reboot is needed afterwards to load the new driver)"
  else
    manual "reboot this node (and the other one after its setup) so the new USB4 RDMA driver is loaded"
  fi
}

PROVIDER_PABI=""

provider_present() {
  # The provider ABI ("rdmavNN") has to match the installed libibverbs: take it from the
  # providers Ubuntu ships next to it.
  local f
  PROVIDER_PABI=""
  for f in "$ROOT$RDMA_LIBDIR"/lib*-rdmav*.so; do
    [[ -e $f && $f != *usb4_rdma* ]] || continue
    if [[ $f =~ -rdmav([0-9]+)\.so$ ]]; then PROVIDER_PABI=${BASH_REMATCH[1]}; break; fi
  done
  [[ -n $PROVIDER_PABI ]] || return 1
  [[ -e "$ROOT$RDMA_LIBDIR/libusb4_rdma-rdmav$PROVIDER_PABI.so" && -e "$ROOT/etc/libibverbs.d/usb4_rdma.driver" ]]
}

install_provider() {
  local pabi=$PROVIDER_PABI
  if [[ -z $pabi ]]; then
    (( DRY_RUN )) || die "no libibverbs providers in $RDMA_LIBDIR." "install them: sudo apt install ibverbs-providers"
    pabi=59
  fi
  local so="$RDMA_LIBDIR/libusb4_rdma-rdmav$pabi.so" drv="/etc/libibverbs.d/usb4_rdma.driver"
  local ver up
  ver=$(dpkg-query -W -f='${Version}' libibverbs1 2>/dev/null || true)
  up=${ver#*:}; up=${up%%-*}
  [[ $up =~ ^[0-9]+(\.[0-9]+)*$ ]] || { (( DRY_RUN )) && up="<version>"; } ||
    die "cannot tell the installed libibverbs version ('$ver')." "install it: sudo apt install libibverbs1 ibverbs-providers"
  info "libibverbs needs a provider to see the usb4_rdma devices. The installer builds it from"
  info "rdma-core $up (the version Ubuntu ships) plus donnerkeule's provider patches."
  local want_sha=${RDMA_CORE_SHA256[$up]:-}
  if [[ -z $want_sha ]]; then
    warn "no SHA-256 is known for rdma-core $up, so the download cannot be verified"
    if (( ! ALLOW_UNSUPPORTED )); then
      manual "build the usb4_rdma provider for rdma-core $up yourself (donnerkeule packaging/rdma-core-patches), or re-run with --allow-unsupported to build it from the unverified tarball"
      return 1
    fi
  fi
  confirm "Download rdma-core $up from github.com and build the usb4_rdma provider?" ||
    { manual "build the usb4_rdma provider (donnerkeule packaging/rdma-core-patches)"; return 1; }
  local tarball="https://github.com/linux-rdma/rdma-core/releases/download/v$up/rdma-core-$up.tar.gz"
  local bdir="$TMP/rdma-core"
  show_cmd "curl -fL $tarball | tar xz"
  show_cmd "patch -p1 < donnerkeule/packaging/rdma-core-patches/* (in the order of its series file)"
  show_cmd "cmake -G Ninja -DNO_MAN_PAGES=1 -DNO_PYVERBS=1 && ninja lib/libusb4_rdma-rdmav$pabi.so"
  if (( ! DRY_RUN )); then
    mkdir -p "$bdir"
    curl -fsSL --retry 3 -o "$TMP/rdma-core.tar.gz" "$tarball" ||
      die "could not download rdma-core $up." "check the internet connection, or that $tarball exists."
    if [[ -n $want_sha ]]; then
      [[ "$(sha256sum "$TMP/rdma-core.tar.gz" | awk '{ print $1 }')" == "$want_sha" ]] ||
        die "the rdma-core $up tarball has the wrong SHA-256." "do not continue; report this at https://github.com/spule-dev/spule/issues"
      ok "rdma-core $up tarball: SHA-256 verified"
    fi
    tar -xzf "$TMP/rdma-core.tar.gz" -C "$bdir" --strip-components=1 ||
      die "could not unpack the rdma-core $up tarball."
    local p
    while IFS= read -r p || [[ -n $p ]]; do
      [[ -n $p && $p != \#* ]] || continue
      if ! patch -d "$bdir" -p1 --forward --quiet <"$DONNERKEULE_DIR/packaging/rdma-core-patches/$p"; then
        if [[ $p == *verbs.h* ]]; then
          info "skipping static-only patch $p on rdma-core $up (building with -DENABLE_STATIC=0)"
          continue
        fi
        die "donnerkeule's patch $p does not apply to rdma-core $up." "update donnerkeule (git -C $DONNERKEULE_DIR pull) and re-run."
      fi
    done <"$DONNERKEULE_DIR/packaging/rdma-core-patches/series"
    run_logged "rdma-core-configure" cmake -S "$bdir" -B "$bdir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DNO_MAN_PAGES=1 -DNO_PYVERBS=1 -DENABLE_STATIC=0 -DCMAKE_SKIP_RPATH=ON ||
      die "configuring rdma-core failed." "the log names the missing package; install it and re-run."
    run_logged "rdma-core-provider" ninja -C "$bdir/build" "lib/libusb4_rdma-rdmav$pabi.so" ||
      die "building the usb4_rdma provider failed." \
          "the provider ABI must match libibverbs ($pabi); see the log above."
  fi
  as_root install -D -m 644 "$bdir/build/lib/libusb4_rdma-rdmav$pabi.so" "$ROOT$so"
  put_file root "$drv" 644 <<<"driver usb4_rdma"
  (( DRY_RUN )) || note_done "installed libibverbs provider $so"
}

install_udev_rule() {
  local sys="/usr/lib/udev/rules.d/60-rdma-persistent-naming.rules" etc="/etc/udev/rules.d/60-rdma-persistent-naming.rules" src
  if [[ -f "$ROOT$etc" ]] && grep -q 'KERNEL!="usb4_rdma\*"' "$ROOT$etc"; then
    ok "udev keeps the usb4_rdma* names ($etc)"
    return 0
  fi
  src="$ROOT$etc"
  [[ -f $src ]] || src="$ROOT$sys"
  if [[ ! -f $src ]]; then
    ok "no rdma-core renaming rule present"
    return 0
  fi
  info "rdma-core's udev rule would rename usb4_rdma* devices; the provider finds them by name."
  # (process substitution, not a pipe: put_file must run in this shell to report changes)
  put_file root "$etc" 644 < <(sed -E '/rdma_rename/ { /KERNEL!="usb4_rdma\*"/! s/SUBSYSTEM=="infiniband", /SUBSYSTEM=="infiniband", KERNEL!="usb4_rdma*", / }' "$src")
  (( LAST_CHANGED )) && try_root udevadm control --reload
  return 0
}

helper_script() {
  cat <<'EOF'
#!/bin/sh
# Copyright 2026 spule-dev
# SPDX-License-Identifier: Apache-2.0
#
# spule-usb4-rdma (installed by spule install.sh): creates the dummy RoCE netdev tbv0 and
# loads thunderbolt_ibverbs with a fixed dmabuf_verbs value. Both TP=2 nodes need the same
# value, so udev must not auto-load the module with the default (see blacklist in
# /etc/modprobe.d/thunderbolt-ibverbs.conf). Settings: /etc/default/spule-usb4-rdma.
#
#   spule-usb4-rdma up | down | status
set -eu
TBV0_ADDR=10.77.0.1/24
DMABUF_VERBS=0
if [ "$(id -u)" -eq 0 ]; then
  CONF=/etc/default/spule-usb4-rdma
  SYS=/sys
else
  CONF=${SPULE_USB4_CONF:-/etc/default/spule-usb4-rdma}
  SYS=${SPULE_SYSFS:-/sys}
fi
if [ -r "$CONF" ]; then
  while IFS='=' read -r k v || [ -n "$k" ]; do
    case $k in
      TBV0_ADDR) [ -n "$v" ] && TBV0_ADDR=$v ;;
      DMABUF_VERBS) [ -n "$v" ] && DMABUF_VERBS=$v ;;
    esac
  done <"$CONF"
fi
MOD=thunderbolt_ibverbs

loaded_value() {
  v=$(cat "$SYS/module/$MOD/parameters/dmabuf_verbs" 2>/dev/null || true)
  case $v in Y|1) echo 1 ;; N|0) echo 0 ;; *) echo "" ;; esac
}
loaded_netdev() { cat "$SYS/module/$MOD/parameters/roce_netdev" 2>/dev/null || true; }
module_loaded() { [ -d "$SYS/module/$MOD" ]; }
users() { cat "$SYS/module/$MOD/refcnt" 2>/dev/null || echo 0; }

up() {
  modprobe dummy
  ip link show tbv0 >/dev/null 2>&1 || ip link add tbv0 type dummy
  ip addr replace "$TBV0_ADDR" dev tbv0
  ip link set tbv0 up
  modprobe ib_uverbs
  if module_loaded; then
    cur=$(loaded_value)
    dev=$(loaded_netdev)
    if [ "$cur" != "$DMABUF_VERBS" ] || [ "$dev" != tbv0 ]; then
      if [ "$(users)" != 0 ]; then
        echo "spule-usb4-rdma: $MOD is loaded with dmabuf_verbs=$cur roce_netdev=$dev and in use; stop spule first" >&2
        exit 1
      fi
      echo "spule-usb4-rdma: reloading $MOD (dmabuf_verbs=$cur roce_netdev=$dev -> $DMABUF_VERBS tbv0)"
      rmmod "$MOD"   # modprobe -r fails on the configfs dependency
    fi
  fi
  module_loaded || modprobe "$MOD" roce_netdev=tbv0 dmabuf_verbs="$DMABUF_VERBS"
  cur=$(loaded_value)
  dev=$(loaded_netdev)
  if [ "$cur" != "$DMABUF_VERBS" ] || [ "$dev" != tbv0 ]; then
    echo "spule-usb4-rdma: $MOD has dmabuf_verbs=$cur roce_netdev=$dev, expected $DMABUF_VERBS tbv0" >&2
    exit 1
  fi
  echo "spule-usb4-rdma: tbv0 $TBV0_ADDR, $MOD dmabuf_verbs=$DMABUF_VERBS"
}

down() {
  if module_loaded; then
    if [ "$(users)" != 0 ]; then
      echo "spule-usb4-rdma: $MOD is in use (refcnt $(users)); stop spule first" >&2
      exit 1
    fi
    rmmod "$MOD"
  fi
  ip link del tbv0 2>/dev/null || true
}

status() {
  if module_loaded; then echo "$MOD: loaded, dmabuf_verbs=$(loaded_value), roce_netdev=$(loaded_netdev), refcnt=$(users)"; else echo "$MOD: not loaded"; fi
  ip -brief addr show tbv0 2>/dev/null || echo "tbv0: missing"
  found=""
  for d in "$SYS"/class/infiniband/usb4_rdma*; do [ -e "$d" ] && found="$found ${d##*/}"; done
  echo "RDMA devices:${found:- none}"
}

case ${1:-} in
  up) up ;;
  down) down ;;
  status) status ;;
  *) echo "usage: spule-usb4-rdma up|down|status" >&2; exit 2 ;;
esac
EOF
}

rdma_devices() {
  local d
  for d in "$ROOT"/sys/class/infiniband/usb4_rdma*; do [[ -e $d ]] && printf '%s\n' "${d##*/}"; done
  return 0
}

phase_rdma() {
  step "TP=2: USB4 RDMA driver"
  local mm
  mm=$(kernel_mm)
  if ! ver_ge "$mm" "$MIN_KERNEL_RDMA"; then
    warn "kernel $KVER is older than $MIN_KERNEL_RDMA: the USB4 RDMA driver cannot be installed yet"
    kernel_guide
    return 0
  fi
  ok "kernel $KVER (>= $MIN_KERNEL_RDMA)"
  if grep -qi "enabled" <<<"$(mokutil --sb-state 2>/dev/null || true)"; then
    warn "Secure Boot is on: DKMS modules must be signed with a key the firmware trusts (MOK)"
    manual "$(cat <<'EOF'
enroll the DKMS signing key once (Secure Boot is on):
     sudo mokutil --import /var/lib/shim-signed/mok/MOK.der
     choose a one-time password, reboot, and pick "Enroll MOK" in the blue MOK manager screen
EOF
)"
  fi

  [[ -n $TBV0_ADDR ]] || { if [[ $ROLE == leader ]]; then TBV0_ADDR=10.77.0.1/24; else TBV0_ADDR=10.77.0.2/24; fi; }
  info "dummy RoCE netdev tbv0: $TBV0_ADDR; driver mode dmabuf_verbs=$DMABUF_VERBS (must be the same on both nodes)"
  local memlock
  memlock=$(ulimit -l 2>/dev/null || echo unlimited)
  if [[ $memlock =~ ^[0-9]+$ ]] && (( memlock < 8192 )); then
    warn "RLIMIT_MEMLOCK is ${memlock} KiB; RDMA needs at least 8192 KiB (8 MiB)"
    manual "raise memlock (e.g. '* soft memlock unlimited' / '* hard memlock unlimited' in /etc/security/limits.d/90-spule-rdma.conf) and re-login"
  fi
  if command -v nmcli >/dev/null 2>&1 && grep -qx tbv0 <<<"$(nmcli -t -f NAME connection show 2>/dev/null || true)"; then
    warn "NetworkManager has a connection 'tbv0' (from the donnerkeule README); spule-usb4-rdma.service manages tbv0 now"
    manual "remove the NetworkManager connection: nmcli connection delete tbv0"
  fi

  apt_install "RDMA userspace" rdma-core ibverbs-utils ibverbs-providers libibverbs-dev perftest kmod iproute2 ||
    { manual "install the TP=2 packages, then re-run ./install.sh --only rdma"; return 0; }

  driver_plan
  local need_provider=0
  if provider_present; then
    ok "libibverbs provider usb4_rdma present ($RDMA_LIBDIR/libusb4_rdma-rdmav$PROVIDER_PABI.so)"
  else
    need_provider=1
  fi
  if (( DRV_NEED )); then
    local drv_pkgs=(build-essential dkms git patch curl xz-utils)
    if [[ ! -e "$ROOT/lib/modules/$KVER/build" ]] && command -v apt-cache >/dev/null 2>&1 &&
       apt-cache show "linux-headers-$KVER" >/dev/null 2>&1; then
      drv_pkgs+=("linux-headers-$KVER")
    fi
    apt_install "driver build (DKMS)" "${drv_pkgs[@]}" ||
      { manual "install the driver build packages, then re-run ./install.sh --only rdma"; return 0; }
    if [[ ! -e "$ROOT/lib/modules/$KVER/build" ]] && (( ! DRY_RUN )); then
      die "no kernel headers for $KVER (/lib/modules/$KVER/build)." \
          "install the headers that belong to your kernel (sudo apt install linux-headers-$KVER, or the matching mainline linux-headers-*.deb)."
    fi
  fi
  if (( need_provider )); then
    apt_install "provider build" build-essential git cmake ninja-build pkg-config patch curl python3 \
      libnl-3-dev libnl-route-3-dev libudev-dev ||
      { manual "install the provider build packages, then re-run ./install.sh --only rdma"; return 0; }
  fi
  if (( DRV_NEED || need_provider )); then
    ensure_donnerkeule_src || return 0
  fi
  if (( DRV_NEED )); then install_driver_dkms || return 0; fi
  if (( need_provider )); then install_provider || return 0; fi

  if [[ ! -f "$ROOT/etc/modprobe.d/thunderbolt-ibverbs.conf" || ! -f "$ROOT/etc/default/spule-usb4-rdma" ||
        ! -x "$ROOT/usr/local/sbin/spule-usb4-rdma" || ! -f "$ROOT/etc/systemd/system/spule-usb4-rdma.service" ||
        "$(systemctl is-enabled spule-usb4-rdma.service 2>/dev/null || true)" != enabled ]] ||
     ! grep -qx "TBV0_ADDR=$TBV0_ADDR" "$ROOT/etc/default/spule-usb4-rdma" ||
     ! grep -qx "DMABUF_VERBS=$DMABUF_VERBS" "$ROOT/etc/default/spule-usb4-rdma"; then
    if ! confirm "Configure USB4 RDMA system files (udev, modprobe, tbv0 boot service; uses sudo)?"; then
      manual "configure USB4 RDMA system files: ./install.sh --only rdma"
      return 0
    fi
  fi

  install_udev_rule

  local cfg_changed=0
  put_file root /etc/modprobe.d/thunderbolt-ibverbs.conf 644 <<EOF
# Written by spule install.sh for TP=2 over USB4 RDMA (donnerkeule).
# thunderbolt_net claims the DMA rings the RDMA rails need.
blacklist thunderbolt_net
# No udev auto-load: spule-usb4-rdma.service loads the module after tbv0 exists, with the
# same dmabuf_verbs value on both nodes (a mismatch fails the handshake: HELLO -110).
blacklist thunderbolt_ibverbs
options thunderbolt_ibverbs roce_netdev=tbv0 dmabuf_verbs=$DMABUF_VERBS
EOF
  (( LAST_CHANGED )) && cfg_changed=1
  local f
  for f in "$ROOT"/etc/modules-load.d/*.conf; do
    [[ -f $f ]] || continue
    if grep -qE '^[[:space:]]*thunderbolt_(net|ibverbs)' "$f"; then
      warn "${f#"$ROOT"} loads $(grep -oE '^[[:space:]]*thunderbolt_(net|ibverbs)' "$f" | tr -d ' ' | head -n 1) at boot; spule-usb4-rdma.service does that now"
      manual "remove the thunderbolt_* line from ${f#"$ROOT"}"
    fi
  done

  put_file root /etc/default/spule-usb4-rdma 644 <<EOF
# spule USB4 RDMA settings (spule install.sh). DMABUF_VERBS must be the same on both nodes.
TBV0_ADDR=$TBV0_ADDR
DMABUF_VERBS=$DMABUF_VERBS
EOF
  (( LAST_CHANGED )) && cfg_changed=1
  put_file root /usr/local/sbin/spule-usb4-rdma 755 < <(helper_script)
  (( LAST_CHANGED )) && cfg_changed=1
  local unit_changed=0
  put_file root /etc/systemd/system/spule-usb4-rdma.service 644 <<'EOF'
# Installed by spule install.sh
[Unit]
Description=spule: dummy RoCE netdev tbv0 and thunderbolt_ibverbs for TP=2
DefaultDependencies=no
After=local-fs.target systemd-modules-load.service systemd-udevd.service
Conflicts=shutdown.target
Before=network-pre.target shutdown.target
Wants=network-pre.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/spule-usb4-rdma up
ExecStop=-/usr/local/sbin/spule-usb4-rdma down

[Install]
WantedBy=multi-user.target
EOF
  unit_changed=$LAST_CHANGED
  if command -v nmcli >/dev/null 2>&1 || [[ -d "$ROOT/etc/NetworkManager/conf.d" ]]; then
    put_file root /etc/NetworkManager/conf.d/90-spule-tbv0.conf 644 <<'EOF'
# Installed by spule install.sh: tbv0 is a dummy netdev managed by spule-usb4-rdma.service.
[keyfile]
unmanaged-devices=interface-name:tbv0
EOF
    if (( LAST_CHANGED )) && command -v nmcli >/dev/null 2>&1; then
      try_root nmcli general reload
    fi
  fi
  (( unit_changed )) && as_root systemctl daemon-reload
  if [[ "$(systemctl is-enabled spule-usb4-rdma.service 2>/dev/null || true)" != enabled ]]; then
    as_root systemctl enable spule-usb4-rdma.service
  else
    ok "spule-usb4-rdma.service is enabled (runs at every boot)"
  fi

  local loaded="" netdev="" refcnt=0 mdir="$ROOT/sys/module/thunderbolt_ibverbs"
  if [[ -d $mdir ]]; then
    loaded=$(cat "$mdir/parameters/dmabuf_verbs" 2>/dev/null || echo "?")
    netdev=$(cat "$mdir/parameters/roce_netdev" 2>/dev/null || echo "?")
  fi
  refcnt=$(cat "$mdir/refcnt" 2>/dev/null || echo 0)
  case $loaded in Y) loaded=1 ;; N) loaded=0 ;; esac
  if [[ -n $loaded && $loaded == "$DMABUF_VERBS" && $netdev == tbv0 && $refcnt != 0 ]]; then
    ok "thunderbolt_ibverbs is loaded (dmabuf_verbs=$loaded, roce_netdev=tbv0) and in use; not touched"
  elif [[ -n $loaded && $loaded == "$DMABUF_VERBS" && $netdev == tbv0 && $cfg_changed == 0 ]]; then
    ok "thunderbolt_ibverbs is already loaded (dmabuf_verbs=$loaded, roce_netdev=tbv0); not restarted"
  elif [[ -n $loaded && $refcnt != 0 ]]; then
    warn "thunderbolt_ibverbs is loaded with dmabuf_verbs=$loaded roce_netdev=$netdev and in use (refcnt $refcnt)"
    manual "stop spule on both nodes, then: sudo systemctl restart spule-usb4-rdma.service"
  elif (( DRV_INSTALLED )); then
    info "spule-usb4-rdma.service starts at the next boot (after the reboot for the new driver)"
  elif confirm "Start spule-usb4-rdma.service now (creates tbv0, loads the driver)?"; then
    if ! root_status systemctl restart spule-usb4-rdma.service; then
      warn "spule-usb4-rdma.service did not start"
      manual "$(cat <<'EOF'
find out why spule-usb4-rdma.service failed:
     sudo systemctl status spule-usb4-rdma.service; sudo journalctl -b -u spule-usb4-rdma.service
     "Key was rejected by service" = Secure Boot: enroll the DKMS key (MOK) and reboot
EOF
)"
      return 0
    fi
  else
    manual "sudo systemctl start spule-usb4-rdma.service (or reboot)"
  fi

  # Rails appear once the other node is up as well.
  local devs="" i wait=${SPULE_INSTALL_RAIL_WAIT:-15}
  (( DRV_INSTALLED )) && wait=0
  for (( i = 0; i < wait; i++ )); do
    devs=$(rdma_devices)
    [[ -n $devs || $DRY_RUN == 1 ]] && break
    sleep 1
  done
  if [[ -n $devs ]]; then
    ok "RDMA devices: $(tr '\n' ' ' <<<"$devs" | sed 's/ *$//')"
    if command -v ibv_devinfo >/dev/null 2>&1; then
      local active
      active=$(ibv_devinfo 2>/dev/null | grep -c "PORT_ACTIVE" || true)
      info "active rails: $active (4 = two cables with two lanes each)"
    fi
    local s
    for s in "$ROOT"/sys/bus/thunderbolt/devices/*-*/rx_speed; do
      [[ -r $s ]] || continue
      info "USB4 link $(basename "$(dirname "$s")"): $(cat "$s" 2>/dev/null || echo '?') x $(cat "$(dirname "$s")/rx_lanes" 2>/dev/null || echo '?') lanes"
    done
  elif (( ! DRV_INSTALLED )); then
    info "no usb4_rdma devices yet. They appear once the other node runs the same setup"
    info "(USB4 cable connected, spule-usb4-rdma.service active there)."
    (( DRY_RUN )) || manual "set up the other node too, then check on both: ibv_devices (should list usb4_rdma*)"
  fi
  (( DRY_RUN )) || note_done "TP=2 RDMA setup (tbv0 $TBV0_ADDR, dmabuf_verbs=$DMABUF_VERBS)"
}

uverbs_users() {
  # PIDs (of this user) that have an RDMA device open, e.g. a running spule
  find "$ROOT"/proc/[0-9]*/fd -maxdepth 1 -lname '/dev/infiniband/uverbs*' 2>/dev/null |
    awk -F/ '{ print $(NF - 2) }' | sort -u | tr '\n' ' ' || true
}

phase_rdma_test() {
  step "TP=2: RDMA test between the nodes"
  select_rocm
  local t="$SRC_DIR/build/$PRESET/spule_test_rdma"
  if [[ ! -x $t ]] && (( ! DRY_RUN )); then
    warn "$t is missing (was libibverbs-dev installed before the build?)"
    manual "rebuild with RDMA support: ./install.sh --only build, then ./install.sh --only rdma-test"
    return 0
  fi
  if [[ -z $(rdma_devices) ]] && (( ! DRY_RUN )); then
    info "no usb4_rdma devices: run the rdma step on both nodes first; skipped"
    return 0
  fi
  local busy
  busy=$(uverbs_users)
  if [[ -n $busy ]]; then
    info "RDMA is in use (PIDs ${busy% }), probably by spule; test skipped"
    return 0
  fi
  if [[ -z $ONLY ]] && (( ASSUME_YES )); then
    info "skipped with --yes (it needs both nodes at the same time); run it with: ./install.sh --only rdma-test"
    return 0
  fi
  local args
  if [[ $ROLE == worker ]]; then
    args=(--rank 1 --peer ":$RDMA_TEST_PORT")
    info "This node waits for node 1. Start './install.sh --only rdma-test' on node 1 now."
  else
    [[ -n $PEER ]] || ask_value PEER "LAN hostname or IP of node 2 (the worker)" "" required
    [[ $PEER =~ ^[A-Za-z0-9._:-]+$ ]] || (( DRY_RUN )) || die "peer must be a hostname or IP address (got '$PEER')."
    args=(--rank 0 --peer "$(host_port "$PEER" "$RDMA_TEST_PORT")")
    info "Start './install.sh --only rdma-test' on node 2 first, then continue here."
  fi
  confirm "Run spule_test_rdma now?" || return 0
  show_cmd "$(quote_cmd timeout 180 "$t" "${args[@]}")"
  (( DRY_RUN )) && return 0
  if timeout 180 "$t" "${args[@]}"; then
    ok "RDMA test passed"
    note_done "spule_test_rdma passed"
  else
    warn "the RDMA test failed"
    manual "$(cat <<EOF
check the RDMA link on both nodes:
     ibv_devices                        lists usb4_rdma* on both nodes?
     sudo spule-usb4-rdma status        same dmabuf_verbs on both nodes?
     sudo dmesg | grep -i thunderbolt_ibverbs   'does not match' or 'HELLO ... -110' = mode mismatch
     then: sudo systemctl restart spule-usb4-rdma.service on both nodes (spule stopped)
EOF
)"
  fi
}

# ----------------------------------------------------------------------------------------
# Step: systemd user service
# ----------------------------------------------------------------------------------------

read_unit_key() {
  # read_unit_key UNIT: sets UNIT_KEY to the API key written in an existing unit ("" if none),
  # KEY_FROM_EXEC, and UNIT_ENV_FILES to its EnvironmentFile= lines. Returns 1 if the unit
  # mentions a key that cannot be read. Never prints the key.
  local line lines="" part val exec_line="" i mentions=0
  UNIT_KEY="" KEY_FROM_EXEC=0 UNIT_ENV_FILES=()
  [[ -f $1 ]] || return 0
  # Drop comments and join continued lines, as systemd does.
  while IFS= read -r line || [[ -n $line ]]; do
    [[ $line =~ ^[[:space:]]*[#\;] ]] && continue
    if [[ $line == *"\\" ]]; then lines+="${line%?} "; else lines+="$line"$'\n'; fi
  done <"$1"
  while IFS= read -r line; do
    # An empty assignment resets what came before.
    if [[ $line =~ ^[[:space:]]*(EnvironmentFile|Environment|ExecStart)[[:space:]]*=[[:space:]]*$ ]]; then
      case ${BASH_REMATCH[1]} in
        EnvironmentFile) UNIT_ENV_FILES=() ;;
        Environment) UNIT_KEY="" ;;
        ExecStart) exec_line="" ;;
      esac
      continue
    fi
    if [[ $line =~ ^[[:space:]]*EnvironmentFile[[:space:]]*=[[:space:]]*(.*)$ ]]; then
      UNIT_ENV_FILES+=("EnvironmentFile=${BASH_REMATCH[1]}")
      continue
    fi
    [[ $line =~ $KEY_PATTERN ]] || continue
    mentions=1
    if [[ $line =~ ^[[:space:]]*ExecStart[[:space:]]*=(.*)$ ]]; then
      exec_line=${BASH_REMATCH[1]}
    elif [[ $line =~ ^[[:space:]]*Environment[[:space:]]*=(.*)$ ]]; then
      systemd_split "${BASH_REMATCH[1]}" || return 1
      for part in "${SPLIT[@]}"; do
        [[ $part == SPULE_API_KEY=* ]] || continue
        val=${part#*=}
        [[ ${val//%%/} != *%* ]] || return 1
        UNIT_KEY=${val//%%/%} mentions=0
      done
    fi
    (( mentions == 0 )) || [[ -n $exec_line ]] || return 1
  done <<<"$lines"
  [[ -n $exec_line ]] || return 0
  # The command line wins over the environment (as in spule serve).
  systemd_split "$exec_line" || return 1
  val="" part=""
  for (( i = 0; i < ${#SPLIT[@]}; i++ )); do
    case ${SPLIT[i]} in
      --api-key) val=${SPLIT[i + 1]:-} part=1 ;;
      --api-key=*) val=${SPLIT[i]#*=} part=1 ;;
    esac
  done
  [[ -n $part && ${val//%%/} != *%* && ${val//\$\$/} != *\$* ]] || return 1
  # After the prefix ":" systemd leaves $$ as it is.
  [[ $val == *\$* && $exec_line =~ ^[[:space:]]*[-@+!|]*: ]] && return 1
  val=${val//%%/%}
  UNIT_KEY=${val//\$\$/\$} KEY_FROM_EXEC=1
}

has_env_key() { grep -qsE '^[[:space:]]*SPULE_API_KEY[[:space:]]*=[[:space:]]*[^[:space:]]' "$1"; }

keep_api_key() {
  # Moves an API key from the unit $1 to the private file $2, which later runs never replace.
  local unit=$1 file=$2 key new
  read_unit_key "$unit" ||
    die "$unit sets an API key in a way this installer cannot read; the service was not changed." \
        "put the line SPULE_API_KEY=... into $file (chmod 600), remove the key from the unit, then re-run."
  # systemd prefers a key in the file to one in Environment=.
  if (( ! KEY_FROM_EXEC )) && [[ " ${UNIT_ENV_FILES[*]} " == *"=-${file//%/%%} "* ]] && has_env_key "$file"; then
    UNIT_KEY=""
  fi
  if [[ -n $UNIT_KEY ]]; then
    key=$UNIT_KEY
    [[ $key != *[[:cntrl:]]* ]] || die "the API key in $unit contains a control character; the service was not changed."
    key=${key//\\/\\\\}
    key=${key//\"/\\\"}
    key=${key//\`/\\\`}
    key=${key//\$/\\\$}
    info "keeping the API key of the existing service: it moves to $file (readable only by you)"
    if (( ! DRY_RUN )); then
      mkdir -p "$(dirname "$file")"
      new=$(mktemp "$file.XXXXXX") # mktemp creates it with mode 0600
      { grep -v '^[[:space:]]*SPULE_API_KEY[[:space:]]*=' "$file" 2>/dev/null || true
        printf 'SPULE_API_KEY="%s"\n' "$key"; } >"$new"
      mv -f "$new" "$file"
      note_done "moved the API key to $file"
    fi
  fi
  if [[ -f $file && "$(stat -c %a "$file")" != 600 ]]; then run chmod 600 "$file"; fi
  if grep -qsE -- "$KEY_PATTERN" "$unit.bak-spule"; then run chmod 600 "$unit.bak-spule"; fi
}

phase_service() {
  step "systemd service"
  BIN="$PREFIX/bin/spule"
  [[ -n $MODEL_DIR ]] || MODEL_DIR=$(default_model_dir)
  if (( ! DRY_RUN )); then
    if [[ ! -x $BIN ]]; then
      info "$BIN is not installed yet: service skipped"
      manual "build spule (./install.sh --only build), then ./install.sh --only service"
      return 0
    fi
    if ! model_dir_ready "$MODEL_DIR"; then
      info "no complete model in $MODEL_DIR yet: service skipped"
      manual "download the model (./install.sh --only model), then ./install.sh --only service"
      return 0
    fi
  fi

  local ctx slots dcache
  if (( PHYS_GIB >= 120 )); then ctx=1048576 slots=12 dcache=32
  elif (( PHYS_GIB >= 88 )); then ctx=524288 slots=8 dcache=32
  else ctx=262144 slots=6 dcache=16
  fi
  [[ $ROLE != single ]] && (( PHYS_GIB >= 120 )) && dcache=64
  local ctx_note=0
  if [[ -z $MAX_CONTEXT && $ROLE == single ]]; then
    MAX_CONTEXT=$ctx
  elif [[ -z $MAX_CONTEXT ]]; then
    # Both TP=2 nodes need the same value, and this node does not know the other one's RAM.
    info "TP=2: both nodes must use the same context length. For ${PHYS_GIB} GiB RAM: $ctx."
    info "With nodes of different size use the smaller one's: 262144 (64 GB), 524288 (96 GB), 1048576 (128 GB)."
    ask_value MAX_CONTEXT "Context length (--max-context), the same on both nodes" "$ctx" required
    [[ $MAX_CONTEXT =~ ^[1-9][0-9]*$ ]] || die "the context length must be a positive number (got '$MAX_CONTEXT')."
    (( ASSUME_YES )) && ctx_note=1
  fi
  local cache_dir="$HOME/.cache/spule/snapshots" avail_gib probe="$HOME"
  [[ -d $HOME/.cache ]] && probe="$HOME/.cache"
  avail_gib=$(( $(df -Pk "$probe" | awk 'NR == 2 { print $4 }') / 1048576 ))
  (( dcache > avail_gib / 4 )) && dcache=$(( avail_gib / 4 ))
  local dcache_label="disabled (< 16 GiB free)"
  (( dcache >= 4 )) && dcache_label="${dcache} GiB"
  info "settings for ${PHYS_GIB} GiB RAM: --max-context $MAX_CONTEXT --mtp-drafts 3 --prefix-cache-slots $slots, disk cache $dcache_label"
  if [[ $ROLE != single ]] && (( dcache < 4 )); then
    warn "TP=2 disk cache disabled on this node (< 16 GiB free); ensure disk cache is disabled on the other node too (or free space and re-run)"
  fi

  local unit name exec
  local disk_args=()
  (( dcache >= 4 )) && disk_args=(--disk-cache-dir "$cache_dir" --disk-cache-max-gb "$dcache")
  case $ROLE in
    single)
      name=spule.service
      exec=$(systemd_quote_cmd "$BIN" serve --model "$MODEL_DIR" --host "$HTTP_HOST" --port "$HTTP_PORT" \
        --max-context "$MAX_CONTEXT" --mtp-drafts 3 --prefix-cache-slots "$slots" "${disk_args[@]}")
      ;;
    leader)
      [[ -n $PEER ]] || ask_value PEER "LAN hostname or IP of node 2 (the worker)" "" required
      [[ $PEER =~ ^[A-Za-z0-9._:-]+$ ]] || (( DRY_RUN )) || die "peer must be a hostname or IP address (got '$PEER')."
      name=spule.service
      exec=$(systemd_quote_cmd "$BIN" serve --model "$MODEL_DIR" --host "$HTTP_HOST" --port "$HTTP_PORT" \
        --max-context "$MAX_CONTEXT" --mtp-drafts 3 --prefix-cache-slots "$slots" \
        --world-size 2 --rdma-peer "$(host_port "$PEER" "$RDMA_PORT")" "${disk_args[@]}")
      ;;
    worker)
      name=spule-worker.service
      local wdisk=()
      (( dcache >= 4 )) && wdisk=(--disk-cache-dir "$cache_dir")
      exec=$(systemd_quote_cmd "$BIN" worker --model "$MODEL_DIR" --max-context "$MAX_CONTEXT" --mtp-drafts 3 \
        --rdma-peer ":$RDMA_PORT" "${wdisk[@]}")
      ;;
  esac
  unit="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$name"
  local restart=on-failure env_lines=""
  if [[ $ROLE == worker ]]; then
    # The worker also ends without an error, e.g. when the leader stops; it must come back then.
    restart=always
  else
    local env_file="${XDG_CONFIG_HOME:-$HOME/.config}/spule/env" own
    keep_api_key "$unit" "$env_file"
    own="EnvironmentFile=-${env_file//%/%%}"
    if [[ " ${UNIT_ENV_FILES[*]} " == *" $own "* ]]; then :
    elif (( KEY_FROM_EXEC )); then UNIT_ENV_FILES+=("$own") # the last file wins
    else UNIT_ENV_FILES=("$own" "${UNIT_ENV_FILES[@]}")
    fi
    env_lines=$(printf '%s\n' "${UNIT_ENV_FILES[@]}")$'\n'
    if [[ ! $HTTP_HOST =~ ^(127\..*|localhost|::1|\[::1\])$ ]] && (( ${#UNIT_ENV_FILES[@]} == 1 )) &&
       [[ -z $UNIT_KEY ]] && ! has_env_key "$env_file" && ! grep -rqsE -- "$KEY_PATTERN" "$unit.d"; then
      warn "spule will listen on $HTTP_HOST without an API key: anyone who can reach port $HTTP_PORT can use it"
      info "To set one, write SPULE_API_KEY=... into $env_file (chmod 600) and restart $name."
    fi
  fi
  put_file user "$unit" 644 <<EOF
# Installed by spule install.sh (role: $ROLE). Re-run the installer to regenerate it.
# Note: user units have no network-online.target; Restart=$restart handles boot races.
[Unit]
Description=spule ($ROLE) NemoChonk-Nano EXL3

[Service]
Type=simple
${env_lines}ExecStart=$exec
Restart=$restart
RestartSec=15
TimeoutStopSec=90

[Install]
WantedBy=default.target
EOF
  local changed=$(( LAST_CHANGED || BIN_CHANGED ))
  if ! systemctl --user show-environment >/dev/null 2>&1 && (( ! DRY_RUN )); then
    warn "no systemd user session here (e.g. under sudo or su)"
    manual "in a normal login session: systemctl --user daemon-reload && systemctl --user enable --now $name"
    return 0
  fi
  run systemctl --user daemon-reload
  run systemctl --user enable "$name"
  if [[ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null || true)" != yes ]]; then
    info "Lingering lets the service start at boot without a login."
    if confirm "Enable lingering for $(id -un)?"; then
      try_run loginctl enable-linger "$(id -un)" || as_root loginctl enable-linger "$(id -un)"
    fi
  fi
  if [[ $ROLE != single ]]; then
    info "TP=2: both nodes need the same --max-context ($MAX_CONTEXT), --mtp-drafts and model."
    info "Start the worker (node 2) first; the leader retries until the worker answers."
  fi
  if (( ctx_note )); then
    manual "TP=2: the other node needs the same context length: ./install.sh --role $( [[ $ROLE == leader ]] && echo worker || echo leader ) --max-context $MAX_CONTEXT"
  fi
  if (( NEED_REBOOT || NEED_RELOGIN )); then
    info "Not starting it now: a reboot/re-login is pending. It starts at the next boot."
    return 0
  fi
  if [[ $ROLE != single ]] && (( ! DRY_RUN )) && [[ -z $(rdma_devices) ]]; then
    info "Not starting it now: there are no usb4_rdma devices yet (see the TP=2 RDMA step)."
    manual "once ibv_devices lists usb4_rdma* on both nodes: systemctl --user start $name (start the worker first)"
    return 0
  fi
  local active
  active=$(systemctl --user is-active "$name" 2>/dev/null || true)
  if [[ $active == active ]] && (( ! changed )); then
    ok "$name is running"
  elif confirm "$( [[ $active == active ]] && echo "Restart $name now with the new settings?" || echo "Start $name now?")"; then
    run systemctl --user restart "$name"
    (( DRY_RUN )) || note_done "started $name"
    if [[ $ROLE != worker ]] && (( ! DRY_RUN )); then
      local probe_host=$HTTP_HOST
      [[ $probe_host == 0.0.0.0 ]] && probe_host=127.0.0.1
      [[ $probe_host == :: ]] && probe_host=::1
      local health_url="http://$(host_port "$probe_host" "$HTTP_PORT")/health"
      local display_url="http://$(host_port "$HTTP_HOST" "$HTTP_PORT")"
      local max_restarts=1
      [[ $ROLE == leader ]] && max_restarts=3
      info "loading the model (first start: a few minutes) ..."
      local i
      for (( i = 0; i < 120; i++ )); do
        if curl -fsS --noproxy '*' --max-time 3 "$health_url" >/dev/null 2>&1; then ok "spule answers on $display_url"; return 0; fi
        # Automatic restarts hide a crash as "activating (auto-restart)", so look at the
        # restart counter as well (it starts at 0 with the restart above).
        local st nrestarts=0
        st=$(systemctl --user show -p ActiveState -p SubState -p NRestarts "$name" 2>/dev/null || true)
        if [[ $st =~ NRestarts=([0-9]+) ]]; then nrestarts=${BASH_REMATCH[1]}; fi
        if [[ $st == *ActiveState=failed* ]] ||
           { [[ $ROLE == single ]] && [[ $st == *SubState=auto-restart* ]]; } ||
           (( nrestarts >= max_restarts )); then
          die "$name failed to start." "see: journalctl --user -u $name -n 50"
        fi
        sleep 5
      done
      info "still loading; follow it with: journalctl --user -u $name -f"
    fi
  fi
}

phase_control() {
  step "spule control"
  info "spule control (web UI) is not part of the main branch yet; nothing was installed."
  info "Once it is merged, re-run ./install.sh --with-control."
}

# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

say_bye() { printf '\nNothing changed. Run ./install.sh --help to see the options.\n'; exit 0; }

summary() {
  step "Summary"
  local d m
  if (( DRY_RUN )); then
    info "Dry run: nothing was changed. Run without --dry-run to apply."
  fi
  for d in "${DONE[@]}"; do ok "$d"; done
  if [[ -n $BIN && -x $BIN && $ROLE != worker ]]; then
    local url="http://$(host_port "$HTTP_HOST" "$HTTP_PORT")"
    info ""
    info "Try it (once the service is up):"
    info "  curl $url/health"
    info "  curl $url/v1/chat/completions -H 'Content-Type: application/json' \\"
    info "       -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'"
    info "Logs: journalctl --user -u spule -f"
  fi
  if (( ${#MANUAL[@]} > 0 )); then
    printf '\n%sStill to do by hand:%s\n' "$C_B$C_Y" "$C_0"
    local n=1
    for m in "${MANUAL[@]}"; do printf '  %d. %s\n' "$n" "$m"; n=$((n + 1)); done
    printf '\nThen run ./install.sh again; finished steps are skipped.\n'
    return 2
  fi
  return 0
}

main() {
  ORIG_ARGS=("$@")
  parse_args "$@"
  (( BASH_VERSINFO[0] >= 4 )) || die "bash 4 or newer is needed."
  (( EUID != 0 )) || die "please run the installer as your normal user, not as root." \
    "run ./install.sh without sudo; it asks for sudo only for the steps that need it."
  load_conf
  validate_args
  TMP=$(mktemp -d "${TMPDIR:-/tmp}/spule-install.XXXXXX")
  trap 'rm -rf "$TMP"' EXIT

  printf '%sspule installer%s  (AMD Strix Halo, EXL3)%s\n' "$C_B" "$C_0" "$( (( DRY_RUN )) && echo "  [dry run: no changes]")"
  ensure_source
  if (( ! DRY_RUN )); then
    LOG_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/spule/install"
    mkdir -p "$LOG_DIR"
  else
    LOG_DIR=$TMP
  fi
  info "source: $SRC_DIR"
  preflight
  choose_role
  select_rocm
  info "ROCm: $ROCM_PATH_SEL (preset $PRESET), binary: $PREFIX/bin/spule, build jobs: $JOBS"
  local steps=() st
  for st in rocm gpu-access gtt build model rdma rdma-test service; do
    [[ $ROLE == single && $st == rdma* ]] && continue
    phase_enabled "$st" && steps+=("$st")
  done
  info "Steps: ${steps[*]} (each one checks first and asks before it changes anything)"
  if [[ -z $ONLY ]] && ! confirm "Start?"; then say_bye; fi
  save_conf

  # Phases record what is left to do with manual(); they only stop the installer via die().
  if phase_enabled rocm; then phase_rocm; fi
  if phase_enabled gpu-access; then phase_gpu_access; fi
  if phase_enabled gtt; then phase_gtt; fi
  if phase_enabled build; then phase_build; fi
  if phase_enabled model; then phase_model; fi
  if [[ $ROLE != single ]]; then
    if phase_enabled rdma; then phase_rdma; fi
    if phase_enabled rdma-test; then phase_rdma_test; fi
  fi
  if phase_enabled service; then phase_service; fi
  if (( WITH_CONTROL )); then phase_control; fi
  save_conf
  local status=0
  summary || status=$?
  exit "$status"
}

main "$@"
