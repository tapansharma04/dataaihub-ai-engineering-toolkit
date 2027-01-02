#!/usr/bin/env bash
# Runs the Samyak GitHub Action. The checked-out project is untrusted data: nothing
# from it is executed, and Python never starts with it as the working directory.
set -euo pipefail

fail() {
  echo "::error::$1"
  exit 2
}

workspace="${GITHUB_WORKSPACE:?}"
work="$(mktemp -d "${RUNNER_TEMP:?}/samyak.XXXXXX")"
export SAMYAK_CACHE_DIR="$work/cache"

read -r -a providers <<<"$(printf '%s' "${SAMYAK_INPUT_PROVIDERS:-}" | tr ',\n' '  ')"
[ "${#providers[@]}" -gt 0 ] || fail "Set at least one provider."
for provider in "${providers[@]}"; do
  case "$provider" in
    anthropic | fireworks | google | nvidia | openai | together) ;;
    *) fail "Unknown provider in the providers input." ;;
  esac
done

target="$(cd "$workspace" && cd -- "${SAMYAK_INPUT_PATH:-.}" && pwd -P)" ||
  fail "The path input is not a directory."

args=()
[ -z "${SAMYAK_INPUT_FAIL_ON:-}" ] || args+=("--fail-on=$SAMYAK_INPUT_FAIL_ON")
[ -z "${SAMYAK_INPUT_FAIL_WITHIN:-}" ] || args+=("--fail-within=$SAMYAK_INPUT_FAIL_WITHIN")
[ "${SAMYAK_INPUT_INCLUDE_NON_APP:-false}" != "true" ] || args+=("--fail-include-non-app")

cd "$work"
if [ -z "${SAMYAK_BIN:-}" ]; then
  "${SAMYAK_PYTHON:-python3}" -I -m venv "$work/venv"
  "$work/venv/bin/python" -I -m pip install --quiet --disable-pip-version-check \
    "${SAMYAK_ACTION_PATH:?}"
  SAMYAK_BIN="$work/venv/bin/samyak"
fi

for provider in "${providers[@]}"; do
  "$SAMYAK_BIN" model update "$provider" ||
    fail "Could not refresh the $provider catalog, so the check was not run."
done

# File names and model ids from the project could look like workflow commands.
token="samyak-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
echo "::stop-commands::$token"
status=0
"$SAMYAK_BIN" app check "${args[@]+"${args[@]}"}" -- "$target" || status=$?
echo "::$token::"

case "$status" in
  0) ;;
  1) echo "::error::This app references models that match the fail settings. See the log above." ;;
  *) echo "::error::Samyak could not complete the check." ;;
esac
exit "$status"
