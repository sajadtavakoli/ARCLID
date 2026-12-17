#!/bin/sh



#--------------------------------------------------------------------------------------------------------
#Configuration
#--------------------------------------------------------------------------------------------------------

# hg2 28x
ref=/work3/sajata/variant-calling/data/ref/hs37d5.fa
bam_file=/work3/sajata/variant-calling/data/aln/HG002.Sequel.15kb.pbmm2.hs37d5.whatshap.haplotag.RTG.10x.trio.bam
gtruth=~/projects/variant-calling/run15/groundtruth/hg002/HG002_chr12-22_SVs_Tier1_v0.6.vcf.gz
bed_file=~/projects/variant-calling/run15/groundtruth/hg002/HG002_chr12-22_SVs_Tier1_v0.6.bed


# relaxed matching
ref_dist_rlx=1000
size_sim_rlx=0.7
overlap_rlx=0

# strict matching 
ref_dist_str=50
size_sim_str=0.9
overlap_str=0.9


# tool's configuration
min_sup=6 # use min_sup =2 for 5x coverage, min_sup=3 for 10x coverage, min_sup=4 for 15x or 20x coverages, and min_sup=6 for >=25x coverages
work_dir=./
output=./truvari
preds=./preds_indel_chr12_22.vcf.gz






#--------------------------------------------------------------------------------------------------------
#Running Svision-pro
#--------------------------------------------------------------------------------------------------------

# Svision-pro variant calling for ccs data- ok
vcf_out_all=HG002.svision_pro_v2.5.s${min_sup}.vcf
model_path=/work3/sajata/variant-calling/runs/run15/evaluation_other_methods/svision_pro/software/SVision-pro/src/pre_process/model_liteunet_256_8_16_32_32_32.pth
/work3/sajata/conda_envs/svisionpro/bin/SVision-pro --target_path $bam_file --genome_path $ref --model_path $model_path --out_path ./ --sample_name HG002 --detect_mode germline --preset hifi --min_supp $min_sup



~/miniconda3/envs/bcftools/bin/bcftools view -i 'INFO/SVTYPE="DEL" || INFO/SVTYPE="INS"' $vcf_out_all -o preds_indel.vcf


# sorting the vcf file
~/miniconda3/envs/bcftools/bin/bcftools sort -o preds_indel.vcf preds_indel.vcf

# compressing the vcf file
~/miniconda3/bin/bgzip -c preds_indel.vcf > preds_indel.vcf.gz

# indexing
~/miniconda3/envs/bcftools/bin/bcftools index -t preds_indel.vcf.gz

# keeping the variants in chrom 12-22 
~/miniconda3/envs/bcftools/bin/bcftools view -r 12,13,14,15,16,17,18,19,20,21,22 -o $preds -Oz preds_indel.vcf.gz

#indexing the vcf.gz file after removing chrom 1-11
~/miniconda3/envs/bcftools/bin/bcftools index -t $preds






#--------------------------------------------------------------------------------------------------------
#Benchmarking
#--------------------------------------------------------------------------------------------------------

# benchmarking using truVari- High confidence regions - All SV sizes
~/miniconda3/bin/truvari bench -b $gtruth -c $preds -o ${output}_relaxed --includebed $bed_file --no-ref b --refdist $ref_dist_rlx --pctsize $size_sim_rlx --pctovl $overlap_rlx --passonly
~/miniconda3/bin/truvari bench -b $gtruth -c $preds -o ${output}_strict --includebed $bed_file --no-ref b --refdist $ref_dist_str --pctsize $size_sim_str --pctovl $overlap_str --passonly


# benchmarking per SV size range (min_max)
size_bins="
50_100 100_200 200_300 300_400 400_500 500_600 600_700 700_800 800_900 900_1000
100_500 500_1000
1000_2000 2000_3000 3000_4000 4000_5000
5000_10000 10000_50000
"

for bin in $size_bins; do
    sizemin=${bin%_*}
    sizemax=${bin#*_}
    
	output=./truvari_relaxed_${bin}
	~/miniconda3/bin/truvari bench -b $gtruth -c $preds -o $output --includebed $bed_file --no-ref b --refdist $ref_dist_rlx --pctsize $size_sim_rlx --pctovl $overlap_rlx --passonly --sizefilt $sizemin --sizemin $sizemin --sizemax $sizemax
	
	output=./truvari_strict_${bin}
	~/miniconda3/bin/truvari bench -b $gtruth -c $preds -o $output --includebed $bed_file --no-ref b --refdist $ref_dist_str --pctsize $size_sim_str --pctovl $overlap_str --passonly --sizefilt $sizemin --sizemin $sizemin --sizemax $sizemax
	
done