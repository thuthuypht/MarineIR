# Rescore the two-phase estimate of Kaggle run 4 (12 systems + rules) on the final uniform gold; CPU, ~10 s.
set -e
cd /home/claude/MarineIR
B=annotations/roles/role_annotation_gold.csv
UG=annotations/roles_uniform/role_annotation_gold.csv
UM=results/20261224T145732Z_role_sheet_uniform_86b4bbb3/role_sheet.json
pop() { name=$1; shift; python tools/role_population.py --base-gold $B --uniform-gold $UG --uniform-meta $UM --boot 10000 --name "$name" ${1:+--runs "$@"} | grep "Role population"; }
pop rules
declare -A RUNS COMB
RUNS[text]="$(ls -d results/20261224T19{0253,1041,1931,2820,3636}Z_role_classifier_* | tr '\n' ' ')"
RUNS[design]="$(ls -d results/20261224T19{4141,4638,5530}Z_role_classifier_* results/20261224T20{0240,0701}Z_role_classifier_* | tr '\n' ' ')"
RUNS[biomed]="$(ls -d results/20261224T20{1409,2033,2725,3415,4105}Z_role_classifier_* | tr '\n' ' ')"
COMB[text]=$(ls -d results/20261224T193644Z_role_combined_*)
COMB[design]=$(ls -d results/20261224T200709Z_role_combined_*)
COMB[biomed]=$(ls -d results/20261224T204112Z_role_combined_*)
for v in text design biomed; do
  pop $v ${RUNS[$v]}
  pop $v+hybrid $(ls -d ${COMB[$v]}/hybrid/seed*)
  pop $v+ensemble ${COMB[$v]}/ensemble/all
  pop $v+hybrid_ensemble ${COMB[$v]}/hybrid_ensemble/all
done
