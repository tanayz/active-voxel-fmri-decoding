#!/usr/bin/env bash
# Assemble the paper's results: merge per-subject Haxby results -> regenerate the number macros
# (numbers.tex, numbers_robustness.tex) -> redraw the figures -> optionally compile a manuscript that
# \inputs those macro files.
#
# Usage (from paper/):  bash build_results.sh <results_dir>
# where <results_dir> contains:
#   haxby_vt_final_s{1..6}.json            (one procedure, one library-version set)
#   haxby_nilearn_baseline_results.json    (same version set)
#   haxby_vt_final_local.json              (optional: second version set, robustness check)
#   haxby_nilearn_baseline_local.json      (optional: second version set, robustness check)
# Optional environment variables:
#   RUN     directory holding the StarPlus and combined-levers outputs (default ../../_run_outputs)
#   EXTRAS  directory with the robustness outputs: null-label leakage, simulation, whole-brain ablation,
#           selection anatomy, selector robustness, closed-form check (default $RUN/robustness_output)
#   MAPS    directory with the selection-frequency / VT / mean-EPI NIfTI maps (draws the anatomy figure)
#   MAIN    manuscript to compile, without .tex (skipped when unset)
#   PYTHON, PYPLOT  interpreters (PYPLOT needs matplotlib; defaults to PYTHON)
set -euo pipefail
R="${1:?results dir}"
RUN="${RUN:-../../_run_outputs}"
PY="${PYTHON:-python}"
PYPLOT="${PYPLOT:-$PY}"

$PY merge_haxby_final.py haxby_vt_final_results.json "$R"/haxby_vt_final_s1.json "$R"/haxby_vt_final_s2.json \
    "$R"/haxby_vt_final_s3.json "$R"/haxby_vt_final_s4.json "$R"/haxby_vt_final_s5.json "$R"/haxby_vt_final_s6.json

ARGS=(--starplus "$RUN/starplus_nested_output/starplus_nested_cv_results.json"
      --starplus-perm "$RUN/starplus_perm_output/starplus_permutation_results.json"
      --combined "$RUN/combined_v2_output/haxby_combined_levers_results.json"
      --nilearn "$R/haxby_nilearn_baseline_results.json"
      --haxby-final haxby_vt_final_results.json)
# second-version-set results: plain name, or the versioned name the local runs write (*_local_sklearn<ver>.json)
first() { for f in "$@"; do [ -f "$f" ] && { echo "$f"; return; }; done; }
HL=$(first "$R/haxby_vt_final_local.json" "$R"/haxby_vt_final_local_sklearn*.json)
NL=$(first "$R/haxby_nilearn_baseline_local.json" "$R"/haxby_nilearn_baseline_local_sklearn*.json)
[ -n "$HL" ] && ARGS+=(--haxby-local "$HL")
[ -n "$NL" ] && ARGS+=(--nilearn-local "$NL")
[ -f "$R/haxby_ladder_results.json" ] && ARGS+=(--ladder "$R/haxby_ladder_results.json")
[ -f "$R/starplus_ablation_results.json" ] && ARGS+=(--starplus-ablation "$R/starplus_ablation_results.json")
EXTRAS="${EXTRAS:-$RUN/robustness_output}"
[ -d "$EXTRAS" ] && ARGS+=(--extras "$EXTRAS")
$PY make_numbers.py "${ARGS[@]}"
[ -f "$EXTRAS/selection_bias_theory.json" ] && $PY make_numbers_robustness.py "$EXTRAS"
[ -f "$EXTRAS/localizer_94subj_results.json" ] && $PY make_numbers_upgrades.py "$EXTRAS"

FIGARGS=(--haxby-final haxby_vt_final_results.json
         --starplus "$RUN/starplus_nested_output/starplus_nested_cv_results.json"
         --starplus-perm "$RUN/starplus_perm_output/starplus_permutation_results.json")
[ -f "$R/starplus_ablation_results.json" ] && FIGARGS+=(--starplus-ablation "$R/starplus_ablation_results.json")
$PYPLOT make_figures.py "${FIGARGS[@]}" 2>&1 | grep -v -i "warn" || true
[ -f "$EXTRAS/leakage_simulation.json" ] && { $PYPLOT make_fig2.py "$EXTRAS/leakage_simulation.json" 2>&1 | grep -v -i "warn" || true; }
[ -n "${MAPS:-}" ] && { $PYPLOT make_fig3.py "$MAPS" "$EXTRAS" haxby_vt_final_results.json 2>&1 | grep -v -i "warn" || true; }
[ -f "$EXTRAS/selection_bias_theory.json" ] && { $PYPLOT make_fig4.py "$EXTRAS/selection_bias_theory.json" "$EXTRAS/correlated_selection_bias.json" "$EXTRAS/localizer_94subj_results.json" . 2>&1 | grep -v -i "warn" || true; }
[ -n "${MAPS:-}" ] && [ -f "$MAPS/localizer_mni_selection_freq.nii.gz" ] && [ -f "$EXTRAS/localizer_94subj_results.json" ] && {
    $PYPLOT make_fig5.py "$MAPS" "$EXTRAS/localizer_94subj_results.json" . 2>&1 | grep -v -i "warn" || true
    [ -f "$EXTRAS/correlated_selection_bias.json" ] && { $PYPLOT make_graphical_abstract.py "$MAPS" "$EXTRAS/localizer_94subj_results.json" "$EXTRAS/correlated_selection_bias.json" . 2>&1 | grep -v -i "warn" || true; }
}

echo "--- checks ---"
for f in numbers.tex numbers_robustness.tex numbers_upgrades.tex; do
    [ -f "$f" ] && echo "$f: unresolved macros (should be 0): $(grep -c '{?}' "$f" || true); PENDING markers (should be 0): $(grep -c PENDING "$f" || true)"
done

if [ -n "${MAIN:-}" ]; then
    pdflatex -interaction=nonstopmode -halt-on-error "$MAIN.tex" > "build_$MAIN.log" 2>&1
    bibtex "$MAIN" >> "build_$MAIN.log" 2>&1
    pdflatex -interaction=nonstopmode -halt-on-error "$MAIN.tex" >> "build_$MAIN.log" 2>&1
    pdflatex -interaction=nonstopmode -halt-on-error "$MAIN.tex" >> "build_$MAIN.log" 2>&1
    echo "pages: $(pdfinfo "$MAIN.pdf" | grep Pages)"
    echo "undefined refs/cites: $(grep -c 'undefined' "$MAIN.log" || true)"
    echo "overfull boxes: $(grep -c Overfull "$MAIN.log" || true)"
fi
