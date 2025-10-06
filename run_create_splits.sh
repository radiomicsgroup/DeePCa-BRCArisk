### Variables to define ###
seed=46848
k=5
cohorts="kConFab TCGA PeterMac PRO VUH"
exp=splits/
#########
i=0
for c in $cohorts
do
    python CLAM/create_splits_seq.py \
        --csv_path info_$c.csv \
        --data_root_dir HE_features/ \
        --splits_dir buffer_splits/cohort_$i \
        --label BRCA \
        --seed $seed \
        --k $k \
        --val_frac 0.1 \
        --test_frac 0.1
    i=$(( $i + 1 ))

done

k=$(( $k - 1))
mkdir -p $exp
for s in $(seq 0 $k)
do
    splits=`ls buffer_splits/cohort_*/splits/splits_$s.csv`
    splits_bool=`ls buffer_splits/cohort_*/splits/splits_$s"_bool.csv"`
    csvstack $splits > $exp/splits_$s.csv
    csvstack $splits_bool > $exp/splits_$s"_bool.csv"
done
rm -rf buffer_splits/
