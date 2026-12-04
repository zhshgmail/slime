#!/usr/bin/env bash
set -euo pipefail
root=${1:?usage: acquire_sources.sh NEW_DIRECTORY}
mkdir -- "$root"
mkdir -- "$root/deps"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export GIT_TERMINAL_PROMPT=0
fetch() {
    local name=$1 url=$2 commit=$3 dest=$4
    git init --quiet --bare "$tmp/$name"
    git --git-dir="$tmp/$name" fetch --quiet --no-tags --depth=1 "$url" "$commit"
    [[ $(git --git-dir="$tmp/$name" rev-parse FETCH_HEAD) == "$commit" ]]
    mkdir "$dest"
    git --git-dir="$tmp/$name" archive "$commit" | tar -x -C "$dest"
    printf '%s %s\n' "$url" "$commit" > "$dest.commit"
}
fetch slime https://github.com/THUDM/slime.git bf14dc21f9500746447f2572d0692e981c4d2a7e "$root/source"
fetch slime-ascend https://gitcode.com/Ascend/slime-ascend.git 8216e89e69371d21c9871aad7d69f638ce44316e "$root/deps/slime-ascend"
fetch mcore https://github.com/NVIDIA/Megatron-LM.git 1dcf0dafa884ad52ffb243625717a3471643e087 "$root/deps/mcore"
fetch te https://gitcode.com/Ascend/TransformerEngineNPU.git 47d604491f2fb6f284fa470352b127ca20e5eaea "$root/deps/te"
fetch adaptor https://gitcode.com/Ascend/MegatronAdaptor.git f707a3b6eb9981532c3419c08ea40a8bb5962af5 "$root/deps/adaptor"
fetch bridge https://github.com/fzyzcjy/Megatron-Bridge.git 35b4ebfc486fb15dcc0273ceea804c3606be948a "$root/deps/bridge"
fetch mbridge https://github.com/ISEEKYAN/mbridge.git 89eb10887887bc74853f89a4de258c0702932a1c "$root/deps/mbridge"
