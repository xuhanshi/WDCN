plink2 --bgen ukb22828_c1_b0_v3.bgen ref-first --hard-call-threshold 0.1 --sample ukb22828_c1_b0_v3.sample --freq --make-pgen --out raw_chr1

awk '/^[^#]/ { if( $5>0.4 && $5<0.6 && ( ($3=="A" && $4=="T") || ($4=="T" && $3=="A") || ($3=="C" && $4=="G") || ($4=="G" && $3=="C") ) ) { print $0 }}' raw_chr1.afreq > ab1.txt

plink2 --pfile raw_chr1 --exclude ab1.txt --extract-col-cond chr1.txt 1 2 --extract-col-cond-min 0.4 --keep select.ethnic --make-pgen --out snpQC_chr1

plink --bfile  UKBB_genotype_res/allchr.select --check-sex --out check.sex

awk '$3==2 || $4==2' check.sex |awk '{print $1,$1}' > done.sexcheck

plink2 --pmerge-list snpQC.list --pmerge-list-dir ./ --keep done.sexcheck --make-pgen --out merge_allchr

plink2 --pfile merge_allchr --geno 0.1 --mind 0.1 --make-pgen --out filter1

plink2 --pfile filter1 --maf 0.001 --make-pgen --out filter2

plink2 --pfile filter2 --make-pgen --out filter3



