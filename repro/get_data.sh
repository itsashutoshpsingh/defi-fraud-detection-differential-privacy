#!/usr/bin/env sh
# Fetch the Farrugia, Ellul and Azzopardi (2020) Ethereum accounts file at the pinned commit and check its hash.
set -eu
dest="${1:-data/raw}"
mkdir -p "$dest"
git clone --quiet https://github.com/sfarrugia15/Ethereum_Fraud_Detection "$dest/Ethereum_Fraud_Detection" 2>/dev/null || true
git -C "$dest/Ethereum_Fraud_Detection" checkout --quiet 7c71cb8d103e94e8d441463803b96a4b80de0f96
f="$dest/Ethereum_Fraud_Detection/Account_Stats/Complete_large.csv"
echo "e596d409269b7feb3b386331396e2ee7e5f0353365746a8d047cefe4085b1b52  $f" | sha256sum -c -
echo "$f"
