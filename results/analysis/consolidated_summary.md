# Consolidated experimental analysis

## Pilot baseline (two-moons, 20 seeds, 100 epochs)

| model | accuracy | NLL | ECE | AURC |
|---|---|---|---|---|
| complex | 0.8337 | 0.3978 | 0.0551 | 0.0604 |
| real | 0.8395 | 0.3932 | 0.0578 | 0.0591 |
| real_matched | 0.8380 | 0.3827 | 0.0455 | 0.0599 |

**Paired (complex - real, sign-flip permutation):**

- accuracy: Δ=-0.0058 (95% CI ±0.0023), p=0.0003
- nll: Δ=+0.0047 (95% CI ±0.0035), p=0.0176
- ece: Δ=-0.0026 (95% CI ±0.0031), p=0.1171
- brier: Δ=+0.0057 (95% CI ±0.0019), p=0.0001

**Paired (complex - real_matched, sign-flip permutation):**

- accuracy: Δ=-0.0043 (95% CI ±0.0017), p=0.0004
- nll: Δ=+0.0151 (95% CI ±0.0054), p=0.0001
- ece: Δ=+0.0097 (95% CI ±0.0045), p=0.0009
- brier: Δ=+0.0072 (95% CI ±0.0023), p=0.0001

**Paired (real_matched - real, sign-flip permutation):**

- accuracy: Δ=-0.0015 (95% CI ±0.0018), p=0.1268
- nll: Δ=-0.0105 (95% CI ±0.0047), p=0.0006
- ece: Δ=-0.0123 (95% CI ±0.0035), p=0.0001
- brier: Δ=-0.0015 (95% CI ±0.0021), p=0.1608


## Experiment A — phase information (two-moons, 20 seeds)

| model | accuracy | NLL | ECE | params |
|---|---|---|---|---|
| complex | 0.8337 | 0.3978 | 0.0551 | nan |
| complex_input_magnitude | 0.5936 | 0.6377 | 0.0585 | nan |
| complex_input_random_phase | 0.5581 | 0.6898 | 0.0413 | nan |
| complex_input_zero_phase | 0.5942 | 0.6376 | 0.0583 | nan |
| complex_no_phase | 0.8542 | 0.3911 | 0.0914 | nan |
| complex_phase | 0.8613 | 0.3514 | 0.0299 | nan |
| complex_phase_only | 0.8672 | 0.3375 | 0.0313 | nan |
| complex_phase_polar | 0.7797 | 0.4917 | 0.0755 | nan |
| complex_polar_input | 0.8337 | 0.3978 | 0.0551 | nan |
| real | 0.8395 | 0.3932 | 0.0578 | nan |
| real_matched | 0.8380 | 0.3827 | 0.0455 | nan |

**Paired (complex_phase - real):**

- accuracy: Δ=+0.0218 (95% CI ±0.0042), p=0.0001
- nll: Δ=-0.0418 (95% CI ±0.0079), p=0.0001

**Paired (complex_phase - complex):**

- accuracy: Δ=+0.0276 (95% CI ±0.0049), p=0.0001
- nll: Δ=-0.0464 (95% CI ±0.0082), p=0.0001

**Paired (complex_phase_only - complex_no_phase):**

- accuracy: Δ=+0.0130 (95% CI ±0.0082), p=0.0016
- nll: Δ=-0.0535 (95% CI ±0.0154), p=0.0001

**Paired (complex_phase - complex_no_phase):**

- accuracy: Δ=+0.0071 (95% CI ±0.0082), p=0.0955
- nll: Δ=-0.0396 (95% CI ±0.0151), p=0.0001


## Experiment B — conflicting evidence (10 seeds)

| conflict | model | accuracy | NLL | ECE |
|---|---|---|---|---|
| 0.0 | complex | 0.9140±0.0109 | 0.2300 | 0.0316 |
| 0.0 | complex_phase | 0.9205±0.0076 | 0.2199 | 0.0168 |
| 0.0 | real | 0.9137±0.0104 | 0.2227 | 0.0301 |
| 0.0 | real_matched | 0.9138±0.0085 | 0.2158 | 0.0183 |
| 0.2 | complex | 0.8548±0.0090 | 0.3688 | 0.0512 |
| 0.2 | complex_phase | 0.8697±0.0077 | 0.3350 | 0.0268 |
| 0.2 | real | 0.8575±0.0083 | 0.3604 | 0.0496 |
| 0.2 | real_matched | 0.8578±0.0117 | 0.3406 | 0.0408 |
| 0.4 | complex | 0.8278±0.0145 | 0.4153 | 0.0656 |
| 0.4 | complex_phase | 0.8477±0.0102 | 0.3739 | 0.0303 |
| 0.4 | real | 0.8315±0.0127 | 0.4124 | 0.0606 |
| 0.4 | real_matched | 0.8313±0.0128 | 0.3874 | 0.0457 |
| 0.6 | complex | 0.8298±0.0103 | 0.4134 | 0.0648 |
| 0.6 | complex_phase | 0.8535±0.0085 | 0.3662 | 0.0315 |
| 0.6 | real | 0.8303±0.0107 | 0.4092 | 0.0615 |
| 0.6 | real_matched | 0.8333±0.0120 | 0.3874 | 0.0491 |
| 0.8 | complex | 0.8522±0.0153 | 0.3675 | 0.0551 |
| 0.8 | complex_phase | 0.8745±0.0106 | 0.3351 | 0.0381 |
| 0.8 | real | 0.8550±0.0162 | 0.3542 | 0.0487 |
| 0.8 | real_matched | 0.8577±0.0143 | 0.3372 | 0.0374 |

**View consistency (agreement between full and single-view predictions):**

| conflict | model | agree view1 | agree view2 | view1 acc | view2 acc |
|---|---|---|---|---|---|
| 0.0 | real | 0.8670 | 0.8565 | 0.8377 | 0.8325 |
| 0.0 | real_matched | 0.8615 | 0.8600 | 0.8342 | 0.8373 |
| 0.0 | complex | 0.8637 | 0.8543 | 0.8358 | 0.8295 |
| 0.0 | complex_phase | 0.8698 | 0.8667 | 0.8443 | 0.8435 |
| 0.2 | real | 0.9220 | 0.7123 | 0.8305 | 0.6978 |
| 0.2 | real_matched | 0.9162 | 0.7205 | 0.8373 | 0.6963 |
| 0.2 | complex | 0.9263 | 0.7090 | 0.8280 | 0.6990 |
| 0.2 | complex_phase | 0.9298 | 0.6922 | 0.8527 | 0.6877 |
| 0.4 | real | 0.9703 | 0.5670 | 0.8272 | 0.5625 |
| 0.4 | real_matched | 0.9673 | 0.5702 | 0.8343 | 0.5608 |
| 0.4 | complex | 0.9738 | 0.5682 | 0.8268 | 0.5665 |
| 0.4 | complex_phase | 0.9505 | 0.5502 | 0.8523 | 0.5350 |
| 0.6 | real | 0.9732 | 0.5755 | 0.8278 | 0.5702 |
| 0.6 | real_matched | 0.9683 | 0.5748 | 0.8335 | 0.5720 |
| 0.6 | complex | 0.9740 | 0.5722 | 0.8265 | 0.5747 |
| 0.6 | complex_phase | 0.9525 | 0.5695 | 0.8520 | 0.5543 |
| 0.8 | real | 0.9205 | 0.7067 | 0.8298 | 0.6927 |
| 0.8 | real_matched | 0.9167 | 0.7150 | 0.8368 | 0.6998 |
| 0.8 | complex | 0.9232 | 0.7045 | 0.8267 | 0.6947 |
| 0.8 | complex_phase | 0.9170 | 0.7083 | 0.8495 | 0.6915 |


## Experiment C — noise and robustness (10 seeds)

### noise_sweep.csv

| test_noise | model | accuracy | NLL | ECE |
|---|---|---|---|---|
| ('0.1',) | complex | 0.8865±0.0084 | 0.2472 | 0.0394 |
| ('0.1',) | complex_phase | 0.9483±0.0163 | 0.1723 | 0.0671 |
| ('0.1',) | real | 0.8910±0.0064 | 0.2354 | 0.0353 |
| ('0.1',) | real_matched | 0.8818±0.0039 | 0.2510 | 0.0412 |
| ('0.2',) | complex | 0.8675±0.0055 | 0.2852 | 0.0237 |
| ('0.2',) | complex_phase | 0.9267±0.0160 | 0.2171 | 0.0521 |
| ('0.2',) | real | 0.8752±0.0062 | 0.2737 | 0.0246 |
| ('0.2',) | real_matched | 0.8700±0.0058 | 0.2834 | 0.0274 |
| ('0.3',) | complex | 0.8497±0.0089 | 0.3489 | 0.0427 |
| ('0.3',) | complex_phase | 0.8890±0.0112 | 0.2948 | 0.0310 |
| ('0.3',) | real | 0.8548±0.0090 | 0.3389 | 0.0404 |
| ('0.3',) | real_matched | 0.8538±0.0072 | 0.3383 | 0.0323 |
| ('0.4',) | complex | 0.8230±0.0119 | 0.4379 | 0.0693 |
| ('0.4',) | complex_phase | 0.8403±0.0106 | 0.3924 | 0.0365 |
| ('0.4',) | real | 0.8303±0.0134 | 0.4298 | 0.0706 |
| ('0.4',) | real_matched | 0.8270±0.0138 | 0.4149 | 0.0575 |
| ('0.5',) | complex | 0.7902±0.0161 | 0.5501 | 0.1030 |
| ('0.5',) | complex_phase | 0.7990±0.0143 | 0.4926 | 0.0734 |
| ('0.5',) | real | 0.7950±0.0156 | 0.5430 | 0.1020 |
| ('0.5',) | real_matched | 0.7963±0.0148 | 0.5104 | 0.0899 |
| ('0.6',) | complex | 0.7603±0.0162 | 0.6827 | 0.1368 |
| ('0.6',) | complex_phase | 0.7673±0.0123 | 0.5883 | 0.1051 |
| ('0.6',) | real | 0.7677±0.0155 | 0.6739 | 0.1361 |
| ('0.6',) | real_matched | 0.7658±0.0159 | 0.6212 | 0.1223 |
### distribution_shift.csv

| shift_x | model | accuracy | NLL | ECE |
|---|---|---|---|---|
| ('0.0',) | complex | 0.9773±0.0062 | 0.0623 | 0.0117 |
| ('0.0',) | complex_phase | 0.9762±0.0068 | 0.0784 | 0.0115 |
| ('0.0',) | real | 0.9755±0.0074 | 0.0687 | 0.0162 |
| ('0.0',) | real_matched | 0.9763±0.0054 | 0.0757 | 0.0262 |
| ('0.5',) | complex | 0.9137±0.0158 | 0.2011 | 0.0318 |
| ('0.5',) | complex_phase | 0.9105±0.0143 | 0.2412 | 0.0349 |
| ('0.5',) | real | 0.9092±0.0214 | 0.2055 | 0.0300 |
| ('0.5',) | real_matched | 0.9092±0.0191 | 0.1995 | 0.0202 |
| ('1.0',) | complex | 0.7993±0.0210 | 0.5129 | 0.1202 |
| ('1.0',) | complex_phase | 0.7918±0.0138 | 0.5112 | 0.1172 |
| ('1.0',) | real | 0.7907±0.0365 | 0.5018 | 0.1185 |
| ('1.0',) | real_matched | 0.7850±0.0411 | 0.4438 | 0.1092 |
| ('1.5',) | complex | 0.6635±0.0296 | 1.0511 | 0.2611 |
| ('1.5',) | complex_phase | 0.6542±0.0200 | 0.8259 | 0.2464 |
| ('1.5',) | real | 0.6528±0.0356 | 0.9997 | 0.2652 |
| ('1.5',) | real_matched | 0.6482±0.0423 | 0.8283 | 0.2518 |

### corruption_sweep.csv

| mode | severity | model | accuracy | NLL |
|---|---|---|---|---|
| gaussian | 0.5 | complex | 0.8253±0.0164 | 0.4244 |
| gaussian | 0.5 | complex_phase | 0.8477±0.0105 | 0.3797 |
| gaussian | 0.5 | real | 0.8308±0.0176 | 0.4167 |
| gaussian | 0.5 | real_matched | 0.8272±0.0160 | 0.4046 |
| gaussian | 1.0 | complex | 0.7987±0.0148 | 0.5338 |
| gaussian | 1.0 | complex_phase | 0.8112±0.0118 | 0.4772 |
| gaussian | 1.0 | real | 0.8027±0.0156 | 0.5282 |
| gaussian | 1.0 | real_matched | 0.7993±0.0146 | 0.4993 |
| gaussian | 2.0 | complex | 0.7238±0.0188 | 0.9405 |
| gaussian | 2.0 | complex_phase | 0.7322±0.0214 | 0.7161 |
| gaussian | 2.0 | real | 0.7320±0.0177 | 0.9204 |
| gaussian | 2.0 | real_matched | 0.7307±0.0186 | 0.8343 |
| none | 0.5 | complex | 0.8350±0.0136 | 0.3904 |
| none | 0.5 | complex_phase | 0.8648±0.0114 | 0.3422 |
| none | 0.5 | real | 0.8432±0.0110 | 0.3813 |
| none | 0.5 | real_matched | 0.8407±0.0116 | 0.3740 |
| none | 1.0 | complex | 0.8350±0.0136 | 0.3904 |
| none | 1.0 | complex_phase | 0.8648±0.0114 | 0.3422 |
| none | 1.0 | real | 0.8432±0.0110 | 0.3813 |
| none | 1.0 | real_matched | 0.8407±0.0116 | 0.3740 |
| none | 2.0 | complex | 0.8350±0.0136 | 0.3904 |
| none | 2.0 | complex_phase | 0.8648±0.0114 | 0.3422 |
| none | 2.0 | real | 0.8432±0.0110 | 0.3813 |
| none | 2.0 | real_matched | 0.8407±0.0116 | 0.3740 |
| scale | 0.5 | complex | 0.8307±0.0074 | 0.3918 |
| scale | 0.5 | complex_phase | 0.7280±0.0262 | 0.5449 |
| scale | 0.5 | real | 0.8242±0.0083 | 0.3960 |
| scale | 0.5 | real_matched | 0.8293±0.0123 | 0.3956 |
| scale | 1.0 | complex | 0.8350±0.0136 | 0.3904 |
| scale | 1.0 | complex_phase | 0.8648±0.0114 | 0.3422 |
| scale | 1.0 | real | 0.8432±0.0110 | 0.3813 |
| scale | 1.0 | real_matched | 0.8407±0.0116 | 0.3740 |
| scale | 2.0 | complex | 0.8348±0.0130 | 0.6057 |
| scale | 2.0 | complex_phase | 0.8553±0.0153 | 0.4055 |
| scale | 2.0 | real | 0.8502±0.0111 | 0.5726 |
| scale | 2.0 | real_matched | 0.8428±0.0117 | 0.5395 |
| swap_features | 0.5 | complex | 0.2738±0.0165 | 4.1161 |
| swap_features | 0.5 | complex_phase | 0.3063±0.0213 | 2.5779 |
| swap_features | 0.5 | real | 0.2760±0.0164 | 3.8552 |
| swap_features | 0.5 | real_matched | 0.2703±0.0191 | 3.4491 |
| swap_features | 1.0 | complex | 0.2738±0.0165 | 4.1161 |
| swap_features | 1.0 | complex_phase | 0.3063±0.0213 | 2.5779 |
| swap_features | 1.0 | real | 0.2760±0.0164 | 3.8552 |
| swap_features | 1.0 | real_matched | 0.2703±0.0191 | 3.4491 |
| swap_features | 2.0 | complex | 0.2738±0.0165 | 4.1161 |
| swap_features | 2.0 | complex_phase | 0.3063±0.0213 | 2.5779 |
| swap_features | 2.0 | real | 0.2760±0.0164 | 3.8552 |
| swap_features | 2.0 | real_matched | 0.2703±0.0191 | 3.4491 |
| zero_feature0 | 0.5 | complex | 0.7863±0.0133 | 0.4958 |
| zero_feature0 | 0.5 | complex_phase | 0.7825±0.0107 | 0.5810 |
| zero_feature0 | 0.5 | real | 0.7857±0.0141 | 0.4914 |
| zero_feature0 | 0.5 | real_matched | 0.7817±0.0153 | 0.4826 |
| zero_feature0 | 1.0 | complex | 0.7863±0.0133 | 0.4958 |
| zero_feature0 | 1.0 | complex_phase | 0.7825±0.0107 | 0.5810 |
| zero_feature0 | 1.0 | real | 0.7857±0.0141 | 0.4914 |
| zero_feature0 | 1.0 | real_matched | 0.7817±0.0153 | 0.4826 |
| zero_feature0 | 2.0 | complex | 0.7863±0.0133 | 0.4958 |
| zero_feature0 | 2.0 | complex_phase | 0.7825±0.0107 | 0.5810 |
| zero_feature0 | 2.0 | real | 0.7857±0.0141 | 0.4914 |
| zero_feature0 | 2.0 | real_matched | 0.7817±0.0153 | 0.4826 |
| zero_feature1 | 0.5 | complex | 0.6388±0.0108 | 0.6855 |
| zero_feature1 | 0.5 | complex_phase | 0.6357±0.0145 | 0.8414 |
| zero_feature1 | 0.5 | real | 0.6395±0.0163 | 0.7073 |
| zero_feature1 | 0.5 | real_matched | 0.6515±0.0309 | 0.6731 |
| zero_feature1 | 1.0 | complex | 0.6388±0.0108 | 0.6855 |
| zero_feature1 | 1.0 | complex_phase | 0.6357±0.0145 | 0.8414 |
| zero_feature1 | 1.0 | real | 0.6395±0.0163 | 0.7073 |
| zero_feature1 | 1.0 | real_matched | 0.6515±0.0309 | 0.6731 |
| zero_feature1 | 2.0 | complex | 0.6388±0.0108 | 0.6855 |
| zero_feature1 | 2.0 | complex_phase | 0.6357±0.0145 | 0.8414 |
| zero_feature1 | 2.0 | real | 0.6395±0.0163 | 0.7073 |
| zero_feature1 | 2.0 | real_matched | 0.6515±0.0309 | 0.6731 |


## Experiment D — uncertainty and OOD (10 seeds)

| model | OOD AUROC (confidence) | ID conf | OOD conf |
|---|---|---|---|
| complex | 0.2469 | 0.8848 | 0.9471 |
| complex_phase | 0.4001 | 0.8680 | 0.8955 |
| real | 0.2693 | 0.8918 | 0.9445 |
| real_matched | 0.2806 | 0.8774 | 0.9343 |

**Calibration / selective prediction:**

- complex: NLL=0.3896±0.0211, ECE=0.0542, Brier=0.2396, AURC=0.0578, sel-acc@80=0.8931
- complex_phase: NLL=0.3447±0.0229, ECE=0.0289, Brier=0.2076, AURC=0.0554, sel-acc@80=0.9158
- real: NLL=0.3813±0.0195, ECE=0.0565, Brier=0.2320, AURC=0.0553, sel-acc@80=0.9006
- real_matched: NLL=0.3702±0.0226, ECE=0.0428, Brier=0.2298, AURC=0.0553, sel-acc@80=0.8988

**Hidden-magnitude error diagnostics (complex models):**

- ('complex',): AUROC(|z| predicting error)=0.3655
- ('complex_phase',): AUROC(|z| predicting error)=0.3692


## Experiment E — generalisation (10 seeds)


### two_moons

| model | accuracy | NLL | ECE | params |
|---|---|---|---|---|
| complex | 0.8350 | 0.3904 | 0.0551 | nan |
| complex_phase | 0.8648 | 0.3422 | 0.0273 | nan |
| real | 0.8432 | 0.3813 | 0.0565 | nan |
| real_matched | 0.8407 | 0.3740 | 0.0446 | nan |

Paired (complex_phase - real_matched): accuracy Δ=+0.0242 (p=0.0020), NLL Δ=-0.0318 (p=0.0043)

### circles

| model | accuracy | NLL | ECE | params |
|---|---|---|---|---|
| complex | 0.7854 | 0.4903 | 0.0948 | nan |
| complex_phase | 0.8165 | 0.4358 | 0.0674 | nan |
| real | 0.8112 | 0.5092 | 0.0859 | nan |
| real_matched | 0.8095 | 0.4490 | 0.0544 | nan |

Paired (complex_phase - real_matched): accuracy Δ=-0.0102 (p=0.0020), NLL Δ=+0.0054 (p=0.5661)

### spiral

| model | accuracy | NLL | ECE | params |
|---|---|---|---|---|
| complex | 0.7319 | 0.5274 | 0.0950 | nan |
| complex_phase | 0.7577 | 0.5041 | 0.0577 | nan |
| real | 0.7793 | 0.5106 | 0.0753 | nan |
| real_matched | 0.7679 | 0.4771 | 0.0602 | nan |

Paired (complex_phase - real_matched): accuracy Δ=-0.0445 (p=0.0031), NLL Δ=+0.1073 (p=0.0020)


## Mathematical investigation (10 seeds)

| model | init grad norm | final grad norm | max |grad| | final loss | accuracy |
|---|---|---|---|---|---|
| complex | 1.916 | 0.03262 | 0.383 | 0.2564 | 0.8350 |
| complex_cardioid | 0.035 | 0.00782 | 0.025 | 0.6805 | 0.8030 |
| complex_polar_weights | 1.138 | 0.04948 | 0.209 | 0.2597 | 0.8370 |
| complex_split_relu | 0.651 | 0.05506 | 0.134 | 0.2389 | 0.8465 |

Non-finite gradients observed: 0 of 40 runs.
