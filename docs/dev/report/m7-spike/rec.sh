#!/bin/bash
# usage: WORK=<dir> rec.sh LABEL cmd...   (the command must not contain a pipe)
# Runs the command, stores stdout+stderr in $WORK/log/LABEL.out and appends "LABEL exit=N" to $WORK/log/exits.txt.
: "${WORK:?set WORK to a scratch directory}"
mkdir -p "$WORK/log"
label="$1"; shift
"$@" > "$WORK/log/$label.out" 2>&1
rc=$?
echo "$label exit=$rc" >> "$WORK/log/exits.txt"
echo "$label exit=$rc"
