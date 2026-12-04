# Experiment F — Phase Geometry and Coordinate Invariance

Runs analysed: `phaseF-pilot-20seed`, `phaseF-expand-40seed`

All accuracy values are means over seeds with paired data splits; the paired
sign-flip permutation tests compare each model against the parameter-matched
real baseline (`real_matched`) on identical seeds. Effect size is paired
Cohen's d (mean difference / standard deviation of differences). The primary
comparison family (identity, 90/180-degree rotation, 0.5x/2x scaling, x-axis
reflection; accuracy metric) is corrected with Holm-Bonferroni.

## Dataset: circles

### Accuracy by transform (setting: unseen_rotation)

| transform | complex | complex_input_zero_phase | complex_no_phase | complex_phase | complex_phase_only | real | real_group_avg | real_matched |
|---|---|---|---|---|---|---|---|---|
| anisotropy_0p75 | 0.6836 | 0.7206 | 0.6897 | 0.7150 | 0.6923 | 0.7304 | 0.7301 | 0.7343 |
| anisotropy_1p5 | 0.6880 | 0.7210 | 0.6923 | 0.7168 | 0.6946 | 0.7282 | 0.7298 | 0.7316 |
| identity | 0.7496 | 0.7761 | 0.7491 | 0.7720 | 0.6676 | 0.7803 | 0.7811 | 0.7803 |
| permute_xy | 0.7517 | 0.7761 | 0.7498 | 0.7712 | 0.6711 | 0.7808 | 0.7811 | 0.7806 |
| reflect_x | 0.7506 | 0.7761 | 0.7489 | 0.7722 | 0.6719 | 0.7806 | 0.7811 | 0.7821 |
| reflect_y | 0.7515 | 0.7761 | 0.7498 | 0.7717 | 0.6738 | 0.7812 | 0.7811 | 0.7820 |
| rot_0deg | 0.7496 | 0.7761 | 0.7491 | 0.7720 | 0.6676 | 0.7803 | 0.7811 | 0.7803 |
| rot_120deg | 0.7516 | 0.7761 | 0.7502 | 0.7709 | 0.6744 | 0.7803 | 0.7811 | 0.7819 |
| rot_150deg | 0.7523 | 0.7761 | 0.7503 | 0.7712 | 0.6744 | 0.7799 | 0.7811 | 0.7808 |
| rot_180deg | 0.7517 | 0.7761 | 0.7503 | 0.7714 | 0.6779 | 0.7810 | 0.7811 | 0.7808 |
| rot_210deg | 0.7516 | 0.7761 | 0.7498 | 0.7708 | 0.6806 | 0.7814 | 0.7811 | 0.7820 |
| rot_240deg | 0.7507 | 0.7761 | 0.7492 | 0.7717 | 0.6753 | 0.7805 | 0.7811 | 0.7810 |
| rot_270deg | 0.7507 | 0.7761 | 0.7487 | 0.7714 | 0.6776 | 0.7816 | 0.7811 | 0.7826 |
| rot_300deg | 0.7510 | 0.7761 | 0.7495 | 0.7715 | 0.6729 | 0.7802 | 0.7811 | 0.7809 |
| rot_30deg | 0.7511 | 0.7761 | 0.7495 | 0.7723 | 0.6665 | 0.7817 | 0.7811 | 0.7812 |
| rot_330deg | 0.7514 | 0.7761 | 0.7490 | 0.7722 | 0.6691 | 0.7797 | 0.7811 | 0.7800 |
| rot_60deg | 0.7501 | 0.7761 | 0.7504 | 0.7717 | 0.6694 | 0.7813 | 0.7811 | 0.7817 |
| rot_90deg | 0.7513 | 0.7761 | 0.7500 | 0.7723 | 0.6737 | 0.7821 | 0.7811 | 0.7833 |

### Robustness degradation (accuracy drop from identity)

| model | n | acc_identity | drop_rot_mean | drop_rot90 | drop_rot180 | drop_reflect_x | drop_permute | drop_aniso | drop_scale0.5 | drop_scale2 | drop_combined | acc_mixed_heldout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 40 | 0.7496 | -0.0016 | -0.0017 | -0.0021 | -0.0010 | -0.0021 | 0.0616 | 0.1310 | 0.2069 | 0.0685 | 0.7406 |
| complex_input_zero_phase | 40 | 0.7761 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0551 | 0.2033 | 0.1681 | 0.0854 | 0.7658 |
| complex_no_phase | 40 | 0.7491 | -0.0006 | -0.0010 | -0.0013 | 0.0002 | -0.0007 | 0.0568 | 0.1200 | 0.1606 | 0.0693 | 0.7394 |
| complex_phase | 40 | 0.7720 | 0.0004 | -0.0003 | 0.0006 | -0.0003 | 0.0007 | 0.0552 | 0.1891 | 0.1676 | 0.0840 | 0.7609 |
| complex_phase_only | 40 | 0.6676 | -0.0062 | -0.0062 | -0.0103 | -0.0043 | -0.0035 | -0.0270 | 0.1542 | 0.0013 | 0.0607 | 0.6839 |
| real | 40 | 0.7803 | -0.0005 | -0.0018 | -0.0007 | -0.0003 | -0.0005 | 0.0521 | 0.2242 | 0.1640 | 0.0898 | 0.7715 |
| real_group_avg | 40 | 0.7811 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0512 | 0.2250 | 0.1658 | 0.0899 | 0.7718 |
| real_matched | 40 | 0.7803 | -0.0012 | -0.0030 | -0.0005 | -0.0018 | -0.0003 | 0.0487 | 0.2287 | 0.1609 | 0.0898 | 0.7728 |

## Dataset: quadrants

### Accuracy by transform (setting: unseen_rotation)

| transform | complex | complex_input_zero_phase | complex_no_phase | complex_phase | complex_phase_only | real | real_group_avg | real_matched |
|---|---|---|---|---|---|---|---|---|
| anisotropy_0p75 | 0.8075 | 0.4991 | 0.6461 | 0.9718 | 0.9710 | 0.9684 | 0.5012 | 0.9670 |
| anisotropy_1p5 | 0.8013 | 0.4988 | 0.6390 | 0.9693 | 0.9705 | 0.9676 | 0.5009 | 0.9657 |
| identity | 0.8981 | 0.4952 | 0.6661 | 0.9683 | 0.9684 | 0.9678 | 0.4959 | 0.9678 |
| permute_xy | 0.8998 | 0.4952 | 0.6797 | 0.9685 | 0.9688 | 0.9690 | 0.4960 | 0.9685 |
| reflect_x | 0.0994 | 0.4952 | 0.3217 | 0.0323 | 0.0310 | 0.0307 | 0.4960 | 0.0322 |
| reflect_y | 0.1047 | 0.4952 | 0.3237 | 0.0322 | 0.0298 | 0.0308 | 0.4960 | 0.0328 |
| rot_0deg | 0.8981 | 0.4952 | 0.6661 | 0.9683 | 0.9684 | 0.9678 | 0.4959 | 0.9678 |
| rot_120deg | 0.2851 | 0.4952 | 0.4174 | 0.2212 | 0.2200 | 0.2244 | 0.4957 | 0.2284 |
| rot_150deg | 0.7128 | 0.4952 | 0.6045 | 0.7894 | 0.7908 | 0.7898 | 0.4960 | 0.7900 |
| rot_180deg | 0.9007 | 0.4952 | 0.6914 | 0.9693 | 0.9698 | 0.9693 | 0.4959 | 0.9677 |
| rot_210deg | 0.7211 | 0.4952 | 0.6014 | 0.7792 | 0.7775 | 0.7725 | 0.4957 | 0.7707 |
| rot_240deg | 0.2877 | 0.4952 | 0.4143 | 0.2118 | 0.2115 | 0.2137 | 0.4960 | 0.2158 |
| rot_270deg | 0.1046 | 0.4952 | 0.3170 | 0.0314 | 0.0318 | 0.0306 | 0.4959 | 0.0328 |
| rot_300deg | 0.2813 | 0.4952 | 0.4023 | 0.2208 | 0.2236 | 0.2242 | 0.4957 | 0.2283 |
| rot_30deg | 0.7123 | 0.4952 | 0.5818 | 0.7777 | 0.7783 | 0.7730 | 0.4957 | 0.7663 |
| rot_330deg | 0.7101 | 0.4952 | 0.5810 | 0.7888 | 0.7901 | 0.7874 | 0.4960 | 0.7888 |
| rot_60deg | 0.2870 | 0.4952 | 0.4028 | 0.2101 | 0.2094 | 0.2148 | 0.4960 | 0.2128 |
| rot_90deg | 0.1033 | 0.4952 | 0.3188 | 0.0321 | 0.0309 | 0.0308 | 0.4959 | 0.0327 |

### Robustness degradation (accuracy drop from identity)

| model | n | acc_identity | drop_rot_mean | drop_rot90 | drop_rot180 | drop_reflect_x | drop_permute | drop_aniso | drop_scale0.5 | drop_scale2 | drop_combined | acc_mixed_heldout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 20 | 0.8981 | 0.4339 | 0.7948 | -0.0026 | 0.7987 | -0.0017 | 0.0968 | 0.0391 | 0.2576 | 0.7665 | 0.5029 |
| complex_input_zero_phase | 20 | 0.4952 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.0036 | -0.0055 | -0.0063 | -0.0163 | 0.4958 |
| complex_no_phase | 20 | 0.6661 | 0.1813 | 0.3473 | -0.0253 | 0.3443 | -0.0136 | 0.0271 | 0.0318 | 0.0647 | 0.3306 | 0.5098 |
| complex_phase | 20 | 0.9683 | 0.5109 | 0.9363 | -0.0009 | 0.9360 | -0.0002 | -0.0009 | 0.0282 | -0.0027 | 0.8823 | 0.5267 |
| complex_phase_only | 20 | 0.9684 | 0.5108 | 0.9375 | -0.0013 | 0.9374 | -0.0003 | -0.0021 | 0.0249 | -0.0039 | 0.8738 | 0.5273 |
| real | 20 | 0.9678 | 0.5105 | 0.9371 | -0.0015 | 0.9372 | -0.0012 | 0.0002 | 0.0263 | -0.0011 | 0.8810 | 0.5288 |
| real_group_avg | 20 | 0.4959 | 0.0001 | 0.0000 | 0.0000 | -0.0001 | -0.0001 | -0.0050 | -0.0044 | -0.0058 | -0.0028 | 0.4967 |
| real_matched | 20 | 0.9678 | 0.5101 | 0.9351 | 0.0000 | 0.9355 | -0.0007 | 0.0021 | 0.0435 | 0.0018 | 0.8728 | 0.5286 |

## Dataset: spiral

### Accuracy by transform (setting: unseen_rotation)

| transform | complex | complex_input_zero_phase | complex_no_phase | complex_phase | complex_phase_only | real | real_group_avg | real_matched |
|---|---|---|---|---|---|---|---|---|
| anisotropy_0p75 | 0.6389 | 0.4958 | 0.6307 | 0.6348 | 0.6326 | 0.6128 | 0.4887 | 0.6146 |
| anisotropy_1p5 | 0.6419 | 0.4882 | 0.6438 | 0.6442 | 0.6457 | 0.5869 | 0.4917 | 0.6168 |
| identity | 0.6367 | 0.4953 | 0.6407 | 0.6394 | 0.6377 | 0.6455 | 0.4858 | 0.6191 |
| permute_xy | 0.5170 | 0.4953 | 0.5261 | 0.5199 | 0.5247 | 0.4947 | 0.4854 | 0.5015 |
| reflect_x | 0.6353 | 0.4953 | 0.6350 | 0.6294 | 0.6263 | 0.6475 | 0.4854 | 0.6338 |
| reflect_y | 0.3628 | 0.4953 | 0.3639 | 0.3696 | 0.3717 | 0.3553 | 0.4854 | 0.3687 |
| rot_0deg | 0.6367 | 0.4953 | 0.6407 | 0.6394 | 0.6377 | 0.6455 | 0.4858 | 0.6191 |
| rot_120deg | 0.4244 | 0.4953 | 0.4344 | 0.4282 | 0.4302 | 0.4840 | 0.4866 | 0.4608 |
| rot_150deg | 0.3880 | 0.4953 | 0.3921 | 0.3874 | 0.3922 | 0.4131 | 0.4852 | 0.4181 |
| rot_180deg | 0.3620 | 0.4953 | 0.3578 | 0.3585 | 0.3603 | 0.3547 | 0.4858 | 0.3838 |
| rot_210deg | 0.4074 | 0.4953 | 0.3891 | 0.3969 | 0.3964 | 0.3672 | 0.4866 | 0.4178 |
| rot_240deg | 0.4692 | 0.4953 | 0.4505 | 0.4594 | 0.4605 | 0.4004 | 0.4852 | 0.4555 |
| rot_270deg | 0.5253 | 0.4953 | 0.5101 | 0.5207 | 0.5186 | 0.4542 | 0.4858 | 0.5022 |
| rot_300deg | 0.5747 | 0.4953 | 0.5625 | 0.5726 | 0.5715 | 0.5163 | 0.4866 | 0.5437 |
| rot_30deg | 0.5915 | 0.4953 | 0.6100 | 0.6053 | 0.6053 | 0.6336 | 0.4866 | 0.5873 |
| rot_330deg | 0.6123 | 0.4953 | 0.6059 | 0.6138 | 0.6098 | 0.5863 | 0.4852 | 0.5816 |
| rot_60deg | 0.5310 | 0.4953 | 0.5476 | 0.5388 | 0.5398 | 0.6003 | 0.4852 | 0.5484 |
| rot_90deg | 0.4747 | 0.4953 | 0.4918 | 0.4803 | 0.4822 | 0.5479 | 0.4858 | 0.5017 |

### Robustness degradation (accuracy drop from identity)

| model | n | acc_identity | drop_rot_mean | drop_rot90 | drop_rot180 | drop_reflect_x | drop_permute | drop_aniso | drop_scale0.5 | drop_scale2 | drop_combined | acc_mixed_heldout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 20 | 0.6367 | 0.1493 | 0.1620 | 0.2747 | 0.0013 | 0.1197 | -0.0053 | 0.0111 | -0.0089 | 0.1568 | 0.5221 |
| complex_input_zero_phase | 20 | 0.4953 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0071 | -0.0039 | -0.0032 | 0.0082 | 0.4947 |
| complex_no_phase | 20 | 0.6407 | 0.1542 | 0.1490 | 0.2829 | 0.0058 | 0.1147 | -0.0031 | 0.0021 | 0.0145 | 0.1528 | 0.5160 |
| complex_phase | 20 | 0.6394 | 0.1520 | 0.1591 | 0.2809 | 0.0100 | 0.1195 | -0.0047 | 0.0172 | -0.0023 | 0.1585 | 0.5159 |
| complex_phase_only | 20 | 0.6377 | 0.1498 | 0.1555 | 0.2773 | 0.0113 | 0.1130 | -0.0080 | 0.0237 | -0.0025 | 0.1550 | 0.5208 |
| real | 20 | 0.6455 | 0.1584 | 0.0976 | 0.2907 | -0.0020 | 0.1508 | 0.0586 | 0.2334 | 0.0331 | 0.1869 | 0.5189 |
| real_group_avg | 20 | 0.4858 | -0.0001 | 0.0000 | 0.0000 | 0.0003 | 0.0003 | -0.0059 | -0.0143 | -0.0132 | -0.0137 | 0.4863 |
| real_matched | 20 | 0.6191 | 0.1281 | 0.1174 | 0.2353 | -0.0147 | 0.1176 | 0.0023 | 0.0333 | -0.0127 | 0.1322 | 0.5190 |

## Dataset: two_moons

### Accuracy by transform (setting: unseen_rotation)

| transform | complex | complex_input_zero_phase | complex_no_phase | complex_phase | complex_phase_only | real | real_group_avg | real_matched |
|---|---|---|---|---|---|---|---|---|
| anisotropy_0p75 | 0.8207 | 0.4936 | 0.8536 | 0.8462 | 0.8492 | 0.8255 | 0.4995 | 0.8250 |
| anisotropy_1p5 | 0.8382 | 0.5210 | 0.8162 | 0.8606 | 0.8613 | 0.8481 | 0.5331 | 0.8422 |
| identity | 0.8342 | 0.5932 | 0.8513 | 0.8611 | 0.8650 | 0.8387 | 0.6037 | 0.8380 |
| permute_xy | 0.2786 | 0.5932 | 0.2615 | 0.3133 | 0.3250 | 0.2816 | 0.6037 | 0.2751 |
| reflect_x | 0.3695 | 0.5932 | 0.4601 | 0.4030 | 0.3946 | 0.3771 | 0.6037 | 0.3849 |
| reflect_y | 0.6923 | 0.5932 | 0.5935 | 0.6579 | 0.6723 | 0.6453 | 0.6037 | 0.6386 |
| rot_0deg | 0.8342 | 0.5932 | 0.8513 | 0.8611 | 0.8650 | 0.8387 | 0.6037 | 0.8380 |
| rot_120deg | 0.2689 | 0.5932 | 0.3228 | 0.3202 | 0.3239 | 0.2860 | 0.6037 | 0.2863 |
| rot_150deg | 0.1967 | 0.5932 | 0.2516 | 0.2472 | 0.2512 | 0.2146 | 0.6037 | 0.2155 |
| rot_180deg | 0.1927 | 0.5932 | 0.2096 | 0.2000 | 0.2072 | 0.1722 | 0.6037 | 0.1723 |
| rot_210deg | 0.3974 | 0.5932 | 0.2956 | 0.3580 | 0.3747 | 0.3375 | 0.6037 | 0.3278 |
| rot_240deg | 0.5594 | 0.5932 | 0.4812 | 0.5625 | 0.5723 | 0.5502 | 0.6037 | 0.5374 |
| rot_270deg | 0.6550 | 0.5932 | 0.6202 | 0.6697 | 0.6783 | 0.6566 | 0.6037 | 0.6496 |
| rot_300deg | 0.7301 | 0.5932 | 0.7122 | 0.7460 | 0.7542 | 0.7336 | 0.6037 | 0.7288 |
| rot_30deg | 0.6648 | 0.5932 | 0.7947 | 0.6996 | 0.6885 | 0.6728 | 0.6037 | 0.6803 |
| rot_330deg | 0.7987 | 0.5932 | 0.7842 | 0.8163 | 0.8265 | 0.8023 | 0.6037 | 0.7972 |
| rot_60deg | 0.4651 | 0.5932 | 0.5507 | 0.5087 | 0.5029 | 0.4820 | 0.6037 | 0.4859 |
| rot_90deg | 0.3501 | 0.5932 | 0.4093 | 0.4032 | 0.4017 | 0.3686 | 0.6037 | 0.3703 |

### Robustness degradation (accuracy drop from identity)

| model | n | acc_identity | drop_rot_mean | drop_rot90 | drop_rot180 | drop_reflect_x | drop_permute | drop_aniso | drop_scale0.5 | drop_scale2 | drop_combined | acc_mixed_heldout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| complex | 40 | 0.8342 | 0.3543 | 0.4841 | 0.6415 | 0.4646 | 0.5556 | -0.0040 | 0.0058 | 0.0020 | 0.4837 | 0.5656 |
| complex_input_zero_phase | 40 | 0.5932 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0722 | 0.0708 | 0.1662 | 0.0073 | 0.5779 |
| complex_no_phase | 40 | 0.8513 | 0.3575 | 0.4420 | 0.6417 | 0.3912 | 0.5898 | 0.0350 | 0.0137 | 0.0621 | 0.4245 | 0.6108 |
| complex_phase | 40 | 0.8611 | 0.3583 | 0.4579 | 0.6611 | 0.4581 | 0.5479 | 0.0005 | 0.1297 | 0.0116 | 0.4436 | 0.6329 |
| complex_phase_only | 40 | 0.8650 | 0.3576 | 0.4633 | 0.6578 | 0.4704 | 0.5400 | 0.0036 | 0.1589 | 0.0158 | 0.4388 | 0.5735 |
| real | 40 | 0.8387 | 0.3591 | 0.4702 | 0.6666 | 0.4616 | 0.5572 | -0.0094 | 0.0169 | -0.0053 | 0.4702 | 0.5722 |
| real_group_avg | 40 | 0.6037 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0706 | 0.0960 | 0.1793 | 0.0094 | 0.5877 |
| real_matched | 40 | 0.8380 | 0.3606 | 0.4677 | 0.6657 | 0.4531 | 0.5629 | -0.0042 | 0.0093 | -0.0020 | 0.4648 | 0.5541 |

## Primary paired comparisons (accuracy, Holm-corrected family)

| dataset | transform | model | mean diff | 95% CI | p (raw) | p (Holm) | Cohen's d |
|---|---|---|---|---|---|---|---|
| circles | identity | complex_phase | -0.0083 | ±0.0024 | 1.00e-04 | 0.011 | -1.09 |
| circles | identity | complex_phase_only | -0.1127 | ±0.0240 | 1.00e-04 | 0.011 | -1.46 |
| circles | identity | real_group_avg | +0.0008 | ±0.0022 | 5.22e-01 | 1.000 | +0.11 |
| circles | identity | complex | -0.0307 | ±0.0073 | 1.00e-04 | 0.011 | -1.29 |
| circles | rot_90deg | complex_phase | -0.0110 | ±0.0030 | 1.00e-04 | 0.011 | -1.15 |
| circles | rot_90deg | complex_phase_only | -0.1095 | ±0.0243 | 1.00e-04 | 0.011 | -1.40 |
| circles | rot_90deg | real_group_avg | -0.0022 | ±0.0018 | 2.39e-02 | 0.702 | -0.39 |
| circles | rot_90deg | complex | -0.0320 | ±0.0073 | 1.00e-04 | 0.011 | -1.35 |
| circles | rot_180deg | complex_phase | -0.0095 | ±0.0029 | 1.00e-04 | 0.011 | -1.01 |
| circles | rot_180deg | complex_phase_only | -0.1029 | ±0.0240 | 1.00e-04 | 0.011 | -1.33 |
| circles | rot_180deg | real_group_avg | +0.0002 | ±0.0023 | 8.53e-01 | 1.000 | +0.03 |
| circles | rot_180deg | complex | -0.0291 | ±0.0074 | 1.00e-04 | 0.011 | -1.23 |
| circles | scale_0.5 | complex_phase | +0.0313 | ±0.0029 | 1.00e-04 | 0.011 | +3.37 |
| circles | scale_0.5 | complex_phase_only | -0.0381 | ±0.0071 | 1.00e-04 | 0.011 | -1.67 |
| circles | scale_0.5 | real_group_avg | +0.0045 | ±0.0017 | 1.00e-04 | 0.011 | +0.81 |
| circles | scale_0.5 | complex | +0.0670 | ±0.0146 | 1.00e-04 | 0.011 | +1.43 |
| circles | scale_2 | complex_phase | -0.0150 | ±0.0021 | 1.00e-04 | 0.011 | -2.20 |
| circles | scale_2 | complex_phase_only | +0.0469 | ±0.0180 | 1.00e-04 | 0.011 | +0.81 |
| circles | scale_2 | real_group_avg | -0.0042 | ±0.0015 | 1.00e-04 | 0.011 | -0.87 |
| circles | scale_2 | complex | -0.0767 | ±0.0132 | 1.00e-04 | 0.011 | -1.80 |
| circles | reflect_x | complex_phase | -0.0099 | ±0.0030 | 1.00e-04 | 0.011 | -1.00 |
| circles | reflect_x | complex_phase_only | -0.1103 | ±0.0241 | 1.00e-04 | 0.011 | -1.42 |
| circles | reflect_x | real_group_avg | -0.0010 | ±0.0023 | 3.87e-01 | 1.000 | -0.14 |
| circles | reflect_x | complex | -0.0315 | ±0.0074 | 1.00e-04 | 0.011 | -1.32 |
| circles | heldout_mean | complex_phase | -0.0102 | ±0.0025 | 1.00e-04 | 0.011 | -1.28 |
| circles | heldout_mean | complex_phase_only | -0.0983 | ±0.0231 | 1.00e-04 | 0.011 | -1.32 |
| circles | heldout_mean | complex | -0.0286 | ±0.0067 | 1.00e-04 | 0.011 | -1.33 |
| circles | heldout_mean | real | -0.0004 | ±0.0014 | 5.67e-01 | 1.000 | -0.09 |
| quadrants | identity | complex_phase | +0.0006 | ±0.0031 | 7.86e-01 | 1.000 | +0.08 |
| quadrants | identity | complex_phase_only | +0.0007 | ±0.0023 | 6.19e-01 | 1.000 | +0.13 |
| quadrants | identity | real_group_avg | -0.4718 | ±0.0098 | 1.00e-04 | 0.011 | -21.13 |
| quadrants | identity | complex | -0.0697 | ±0.0246 | 1.00e-04 | 0.011 | -1.24 |
| quadrants | rot_90deg | complex_phase | -0.0006 | ±0.0023 | 6.79e-01 | 1.000 | -0.11 |
| quadrants | rot_90deg | complex_phase_only | -0.0017 | ±0.0027 | 2.31e-01 | 1.000 | -0.28 |
| quadrants | rot_90deg | real_group_avg | +0.4632 | ±0.0098 | 1.00e-04 | 0.011 | +20.72 |
| quadrants | rot_90deg | complex | +0.0706 | ±0.0264 | 1.00e-04 | 0.011 | +1.17 |
| quadrants | rot_180deg | complex_phase | +0.0015 | ±0.0035 | 4.44e-01 | 1.000 | +0.19 |
| quadrants | rot_180deg | complex_phase_only | +0.0020 | ±0.0026 | 1.37e-01 | 1.000 | +0.34 |
| quadrants | rot_180deg | real_group_avg | -0.4718 | ±0.0099 | 1.00e-04 | 0.011 | -20.88 |
| quadrants | rot_180deg | complex | -0.0671 | ±0.0236 | 1.00e-04 | 0.011 | -1.24 |
| quadrants | scale_0.5 | complex_phase | +0.0159 | ±0.0231 | 2.00e-01 | 1.000 | +0.30 |
| quadrants | scale_0.5 | complex_phase_only | +0.0192 | ±0.0212 | 9.44e-02 | 1.000 | +0.40 |
| quadrants | scale_0.5 | real_group_avg | -0.4239 | ±0.0199 | 1.00e-04 | 0.011 | -9.33 |
| quadrants | scale_0.5 | complex | -0.0653 | ±0.0302 | 7.00e-04 | 0.031 | -0.95 |
| quadrants | scale_2 | complex_phase | +0.0051 | ±0.0031 | 1.60e-03 | 0.062 | +0.72 |
| quadrants | scale_2 | complex_phase_only | +0.0064 | ±0.0031 | 2.00e-04 | 0.011 | +0.92 |
| quadrants | scale_2 | real_group_avg | -0.4642 | ±0.0058 | 1.00e-04 | 0.011 | -34.91 |
| quadrants | scale_2 | complex | -0.3254 | ±0.0314 | 1.00e-04 | 0.011 | -4.54 |
| quadrants | reflect_x | complex_phase | +0.0001 | ±0.0029 | 9.40e-01 | 1.000 | +0.01 |
| quadrants | reflect_x | complex_phase_only | -0.0012 | ±0.0029 | 4.47e-01 | 1.000 | -0.19 |
| quadrants | reflect_x | real_group_avg | +0.4637 | ±0.0096 | 1.00e-04 | 0.011 | +21.09 |
| quadrants | reflect_x | complex | +0.0672 | ±0.0251 | 1.00e-04 | 0.011 | +1.17 |
| quadrants | heldout_mean | complex_phase | -0.0052 | ±0.0042 | 2.34e-02 | 0.702 | -0.54 |
| quadrants | heldout_mean | complex_phase_only | -0.0054 | ±0.0046 | 2.42e-02 | 0.702 | -0.52 |
| quadrants | heldout_mean | complex | +0.0964 | ±0.0128 | 1.00e-04 | 0.011 | +3.30 |
| quadrants | heldout_mean | real | +0.0030 | ±0.0030 | 6.12e-02 | 1.000 | +0.43 |
| spiral | identity | complex_phase | +0.0203 | ±0.0136 | 9.10e-03 | 0.300 | +0.65 |
| spiral | identity | complex_phase_only | +0.0186 | ±0.0133 | 1.25e-02 | 0.400 | +0.61 |
| spiral | identity | real_group_avg | -0.1333 | ±0.0135 | 1.00e-04 | 0.011 | -4.34 |
| spiral | identity | complex | +0.0176 | ±0.0145 | 2.90e-02 | 0.783 | +0.53 |
| spiral | rot_90deg | complex_phase | -0.0213 | ±0.0134 | 6.10e-03 | 0.226 | -0.70 |
| spiral | rot_90deg | complex_phase_only | -0.0195 | ±0.0129 | 7.30e-03 | 0.255 | -0.66 |
| spiral | rot_90deg | real_group_avg | -0.0159 | ±0.0110 | 7.30e-03 | 0.255 | -0.64 |
| spiral | rot_90deg | complex | -0.0270 | ±0.0119 | 7.00e-04 | 0.031 | -0.99 |
| spiral | rot_180deg | complex_phase | -0.0253 | ±0.0114 | 8.00e-04 | 0.034 | -0.97 |
| spiral | rot_180deg | complex_phase_only | -0.0235 | ±0.0120 | 1.50e-03 | 0.060 | -0.86 |
| spiral | rot_180deg | real_group_avg | +0.1019 | ±0.0161 | 1.00e-04 | 0.011 | +2.78 |
| spiral | rot_180deg | complex | -0.0218 | ±0.0139 | 6.90e-03 | 0.248 | -0.69 |
| spiral | scale_0.5 | complex_phase | +0.0364 | ±0.0324 | 4.10e-02 | 1.000 | +0.49 |
| spiral | scale_0.5 | complex_phase_only | +0.0283 | ±0.0311 | 8.90e-02 | 1.000 | +0.40 |
| spiral | scale_0.5 | real_group_avg | -0.0857 | ±0.0302 | 2.00e-04 | 0.011 | -1.24 |
| spiral | scale_0.5 | complex | +0.0398 | ±0.0352 | 4.01e-02 | 1.000 | +0.50 |
| spiral | scale_2 | complex_phase | +0.0100 | ±0.0061 | 5.60e-03 | 0.213 | +0.72 |
| spiral | scale_2 | complex_phase_only | +0.0084 | ±0.0060 | 1.47e-02 | 0.456 | +0.61 |
| spiral | scale_2 | real_group_avg | -0.1328 | ±0.0127 | 1.00e-04 | 0.011 | -4.57 |
| spiral | scale_2 | complex | +0.0138 | ±0.0051 | 3.00e-04 | 0.013 | +1.18 |
| spiral | reflect_x | complex_phase | -0.0043 | ±0.0085 | 3.35e-01 | 1.000 | -0.22 |
| spiral | reflect_x | complex_phase_only | -0.0074 | ±0.0094 | 1.41e-01 | 1.000 | -0.34 |
| spiral | reflect_x | real_group_avg | -0.1483 | ±0.0122 | 1.00e-04 | 0.011 | -5.33 |
| spiral | reflect_x | complex | +0.0016 | ±0.0089 | 7.26e-01 | 1.000 | +0.08 |
| spiral | heldout_mean | complex_phase | +0.0013 | ±0.0051 | 6.17e-01 | 1.000 | +0.11 |
| spiral | heldout_mean | complex_phase_only | +0.0038 | ±0.0054 | 2.01e-01 | 1.000 | +0.30 |
| spiral | heldout_mean | complex | +0.0009 | ±0.0040 | 6.73e-01 | 1.000 | +0.09 |
| spiral | heldout_mean | real | -0.0004 | ±0.0025 | 7.49e-01 | 1.000 | -0.07 |
| two_moons | identity | complex_phase | +0.0232 | ±0.0035 | 1.00e-04 | 0.011 | +2.08 |
| two_moons | identity | complex_phase_only | +0.0270 | ±0.0037 | 1.00e-04 | 0.011 | +2.28 |
| two_moons | identity | real_group_avg | -0.2342 | ±0.0091 | 1.00e-04 | 0.011 | -7.95 |
| two_moons | identity | complex | -0.0038 | ±0.0014 | 1.00e-04 | 0.011 | -0.84 |
| two_moons | rot_90deg | complex_phase | +0.0330 | ±0.0060 | 1.00e-04 | 0.011 | +1.69 |
| two_moons | rot_90deg | complex_phase_only | +0.0314 | ±0.0055 | 1.00e-04 | 0.011 | +1.77 |
| two_moons | rot_90deg | real_group_avg | +0.2334 | ±0.0125 | 1.00e-04 | 0.011 | +5.79 |
| two_moons | rot_90deg | complex | -0.0202 | ±0.0052 | 1.00e-04 | 0.011 | -1.21 |
| two_moons | rot_180deg | complex_phase | +0.0277 | ±0.0039 | 1.00e-04 | 0.011 | +2.22 |
| two_moons | rot_180deg | complex_phase_only | +0.0349 | ±0.0047 | 1.00e-04 | 0.011 | +2.31 |
| two_moons | rot_180deg | real_group_avg | +0.4314 | ±0.0104 | 1.00e-04 | 0.011 | +12.83 |
| two_moons | rot_180deg | complex | +0.0204 | ±0.0042 | 1.00e-04 | 0.011 | +1.50 |
| two_moons | scale_0.5 | complex_phase | -0.0972 | ±0.0084 | 1.00e-04 | 0.011 | -3.58 |
| two_moons | scale_0.5 | complex_phase_only | -0.1226 | ±0.0141 | 1.00e-04 | 0.011 | -2.69 |
| two_moons | scale_0.5 | real_group_avg | -0.3210 | ±0.0068 | 1.00e-04 | 0.011 | -14.62 |
| two_moons | scale_0.5 | complex | -0.0002 | ±0.0023 | 8.46e-01 | 1.000 | -0.03 |
| two_moons | scale_2 | complex_phase | +0.0096 | ±0.0028 | 1.00e-04 | 0.011 | +1.07 |
| two_moons | scale_2 | complex_phase_only | +0.0093 | ±0.0028 | 1.00e-04 | 0.011 | +1.04 |
| two_moons | scale_2 | real_group_avg | -0.4155 | ±0.0067 | 1.00e-04 | 0.011 | -19.34 |
| two_moons | scale_2 | complex | -0.0078 | ±0.0022 | 1.00e-04 | 0.011 | -1.07 |
| two_moons | reflect_x | complex_phase | +0.0181 | ±0.0063 | 1.00e-04 | 0.011 | +0.89 |
| two_moons | reflect_x | complex_phase_only | +0.0097 | ±0.0054 | 1.20e-03 | 0.049 | +0.56 |
| two_moons | reflect_x | real_group_avg | +0.2188 | ±0.0118 | 1.00e-04 | 0.011 | +5.73 |
| two_moons | reflect_x | complex | -0.0153 | ±0.0048 | 1.00e-04 | 0.011 | -0.99 |
| two_moons | heldout_mean | complex_phase | +0.0481 | ±0.0153 | 1.00e-04 | 0.011 | +0.97 |
| two_moons | heldout_mean | complex_phase_only | -0.0476 | ±0.0136 | 1.00e-04 | 0.011 | -1.08 |
| two_moons | heldout_mean | complex | -0.0663 | ±0.0070 | 1.00e-04 | 0.011 | -2.93 |
| two_moons | heldout_mean | real | +0.0186 | ±0.0058 | 1.00e-04 | 0.011 | +0.99 |

