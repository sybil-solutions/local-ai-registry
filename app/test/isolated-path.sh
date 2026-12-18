# Sourced after creating the shims in $TMP/bin. Real GPU tools and runtimes
# must stay invisible until the test explicitly adds their stand-ins.
if ((EUID == 0)); then
  echo "Run the client tests as a regular user. The root backend resets PATH." >&2
  exit 1
fi
for tool in awk basename bash cat chmod cp cut date dirname env find flock getent grep head id jq ln ls mkdir \
            mktemp mv node od paste pgrep readlink realpath rm sed setsid sha256sum sleep sort stat tail timeout tr wc xargs; do
  ln -s "$(type -P "$tool")" "$TMP/bin/$tool"
done
export PATH=$TMP/bin
