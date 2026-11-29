#!/usr/bin/env bash
# Refresh data/ (the site snapshot) from a finished campaign directory.
#
# Usage:
#   scripts/refresh-data.sh out/<campaign> [path/to/target/structure.pdb]
#
# The campaign directory must already contain the outputs of
# `./run.py select <config>`: a `<campaign>_top<N>.csv`, `funnel.json` and
# `validation.json`. The target structure defaults to the PD-L1 demo
# structure; pass the real one explicitly when swapping targets.
#
# Beyond copying, this script does three things that matter when a real
# campaign replaces the dry run:
#
#   * it checks that the target structure and validation.json describe the same
#     chain, so the 3D view cannot end up showing a different protein from the
#     one the hotspot list describes;
#   * it writes data/snapshot.json, the provenance manifest the page reads
#     to say where this data came from and when;
#   * it says, here in the terminal, if any row still carries the pipeline's
#     SYNTHETIC marker. The page itself draws every snapshot the same way and
#     labels nothing as synthetic, so this message is the only warning there
#     is that a dry run has been loaded.
#
# Nothing on the page is edited by hand either way.
set -euo pipefail

usage() {
  sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DATA="$REPO_ROOT/data"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 out/<campaign> [target_structure.pdb]" >&2
  exit 2
fi

CAMPAIGN_DIR="$1"
TARGET_STRUCTURE="${2:-$REPO_ROOT/targets/structures/pdl1.pdb}"

if [[ ! -d "$CAMPAIGN_DIR" ]]; then
  echo "error: no such campaign directory: $CAMPAIGN_DIR" >&2
  exit 1
fi

CSV=$(find "$CAMPAIGN_DIR" -maxdepth 1 -name '*_top*.csv' | sort | head -n1)
FUNNEL="$CAMPAIGN_DIR/funnel.json"
VALIDATION="$CAMPAIGN_DIR/validation.json"

for f in "$CSV" "$FUNNEL" "$VALIDATION" "$TARGET_STRUCTURE"; do
  if [[ -z "$f" || ! -f "$f" ]]; then
    echo "error: expected file not found (looked for: ${f:-<campaign>_top*.csv})" >&2
    echo "       run './run.py select <config>' first if the CSV/funnel/validation files are missing." >&2
    exit 1
  fi
done

# ---------------------------------------------------------------- inspection

# Columns the page reads by name. A missing one is not fatal -- the page prints
# an en dash where a value is absent -- but it is worth saying out loud.
REQUIRED_COLUMNS=(
  rank design_id sequence length binder_format generator
  ipsae_min ipsae_consensus esmfold2_ipsae_min ipsae_disagreement
  iptm pae_interaction scrmsd
  cluster_id selection_reason
)

# csv.DictWriter writes CRLF, so the last header name carries a trailing \r.
HEADER=$(head -n 1 "$CSV" | tr -d '\r')
MISSING=()
for col in "${REQUIRED_COLUMNS[@]}"; do
  case ",$HEADER," in
    *",$col,"*) ;;
    *) MISSING+=("$col") ;;
  esac
done

N_COLUMNS=$(awk -F, 'NR==1 {print NF; exit}' "$CSV")
N_ROWS=$(awk 'NR>1 && NF {n++} END {print n+0}' "$CSV")
N_SYNTHETIC=$(awk 'NR>1 && /SYNTHETIC/ {n++} END {print n+0}' "$CSV")

# Chain and residue count as validation.json records them. Parsed with sed
# rather than a JSON library so this script needs nothing installed; if the
# parse fails the cross-check is skipped rather than guessed at.
V_CHAIN=$(sed -n 's/.*"chain"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$VALIDATION" | head -n1)
V_RESIDUES=$(sed -n 's/.*"n_residues"[[:space:]]*:[[:space:]]*\([0-9]\{1,\}\).*/\1/p' "$VALIDATION" | head -n1)

STRUCTURE_WARNING=""
if [[ -n "$V_CHAIN" && -n "$V_RESIDUES" ]]; then
  PDB_RESIDUES=$(awk -v chain="$V_CHAIN" '
    substr($0,1,6)=="ATOM  " && substr($0,22,1)==chain { seen[substr($0,23,5)]=1 }
    END { print length(seen) }
  ' "$TARGET_STRUCTURE")
  if [[ "$PDB_RESIDUES" != "$V_RESIDUES" ]]; then
    STRUCTURE_WARNING="validation.json describes chain $V_CHAIN as $V_RESIDUES residues, but $(basename "$TARGET_STRUCTURE") has $PDB_RESIDUES in that chain."
  fi
else
  STRUCTURE_WARNING="could not read chain/n_residues out of validation.json, so the structure cross-check was skipped."
fi

# ------------------------------------------------------------------- copying

mkdir -p "$WEB_DATA"
cp "$CSV" "$WEB_DATA/campaign.csv"
cp "$FUNNEL" "$WEB_DATA/funnel.json"
cp "$VALIDATION" "$WEB_DATA/validation.json"
cp "$TARGET_STRUCTURE" "$WEB_DATA/target.pdb"

# Provenance manifest. Every field is an observation made just now: where the
# files came from, when, and what is in them. The page cross-checks the row
# count against campaign.csv and says so if they disagree, which catches a
# half-finished refresh.
cat > "$WEB_DATA/snapshot.json" <<JSON
{
  "generated_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "campaign_dir": "$(cd "$CAMPAIGN_DIR" && pwd | sed "s|^$REPO_ROOT/||")",
  "sources": {
    "campaign.csv": "$(basename "$CSV")",
    "funnel.json": "funnel.json",
    "validation.json": "validation.json",
    "target.pdb": "$(cd "$(dirname "$TARGET_STRUCTURE")" && pwd | sed "s|^$REPO_ROOT/||")/$(basename "$TARGET_STRUCTURE")"
  },
  "rows": $N_ROWS,
  "columns": $N_COLUMNS
}
JSON

# ------------------------------------------------------------------ reporting

echo "[OK] refreshed $WEB_DATA from $CAMPAIGN_DIR"
echo "     csv:        $(basename "$CSV")  ($N_ROWS rows, $N_COLUMNS columns)"
echo "     structure:  $TARGET_STRUCTURE"
echo "     manifest:   snapshot.json"
echo

if [[ ${#MISSING[@]} -gt 0 ]]; then
  echo "[WARN] the CSV is missing columns the page reads: ${MISSING[*]}"
  echo "       those values will show as '-' rather than being invented."
  echo
fi

if [[ -n "$STRUCTURE_WARNING" ]]; then
  echo "[WARN] $STRUCTURE_WARNING"
  echo "       pass the campaign's own target structure as the second argument."
  echo "       the page repeats this check in the browser and says so on the page."
  echo
fi

if [[ "$N_SYNTHETIC" -eq 0 ]]; then
  echo "[REAL] no row carries the pipeline's SYNTHETIC marker."
else
  echo "[SYNTHETIC] $N_SYNTHETIC of $N_ROWS rows carry the pipeline's SYNTHETIC marker:"
  echo "            placeholders from a dry run, not designs. The page draws them"
  echo "            exactly as it would real results and labels nothing, so do not"
  echo "            publish this snapshot as a campaign's output."
fi
