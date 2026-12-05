# Experiment G statistical analysis

## conflict (final)
```
model                          accuracy             f1            ece   params
attn_phase                  0.994±0.005    0.990±0.010    0.009±0.004     4040
attn_real                   0.992±0.005    0.987±0.010    0.010±0.005     4008
ccd                         0.983±0.008    0.969±0.016    0.026±0.009     3385
ccd_no_belief               0.983±0.008    0.970±0.018    0.025±0.008     3329
ccd_no_contradiction        0.983±0.008    0.970±0.014    0.026±0.006     3361
ccd_no_imagination          0.983±0.009    0.969±0.016    0.026±0.009     3385
ccd_no_magnitude            0.982±0.006    0.969±0.016    0.028±0.012     3129
ccd_no_phase                0.980±0.013    0.964±0.024    0.041±0.009     2873
ccd_no_recurrence           0.995±0.005    0.992±0.010    0.008±0.003     1689
ccd_no_revision             0.985±0.009    0.974±0.017    0.024±0.009     3384
ccd_random_phase            0.915±0.020    0.839±0.033    0.113±0.016     3385
ccd_shuffled_provenance     0.984±0.009    0.972±0.016    0.024±0.008     3385
complex_belief_rnn          0.985±0.009    0.973±0.017    0.023±0.005     3360
complex_rnn                 0.987±0.009    0.977±0.014    0.014±0.006     3048
complex_rnn_phase           0.986±0.007    0.974±0.013    0.026±0.010     3304
hybrid_ns                   0.991±0.014    0.985±0.023    0.026±0.013     1689
hybrid_ns_matched           0.992±0.005    0.986±0.011    0.021±0.015     3144
imag_complex                0.986±0.007    0.974±0.013    0.026±0.010     3304
imag_real                   0.992±0.006    0.988±0.012    0.019±0.010     3063
real_belief_rnn             0.992±0.007    0.987±0.011    0.019±0.009     1664
real_gru                    0.996±0.005    0.992±0.010    0.008±0.004     4296
real_gru_matched            0.994±0.005    0.991±0.010    0.010±0.005     3024
real_mlp                    0.994±0.005    0.991±0.010    0.009±0.004     1608
real_rnn                    0.992±0.006    0.987±0.012    0.023±0.009     1608
real_rnn_matched            0.992±0.006    0.988±0.012    0.019±0.010     3063
symbolic_belief_only        0.675±0.034    0.301±0.077              —        0
```

## temporal (seq)
```
model                     step_accuracy mean_adaptatio unnecessary_ch   params
attn_phase                  0.943±0.007    0.850±0.192    0.207±0.021     4040
attn_real                   0.943±0.007    0.849±0.195    0.210±0.020     4008
ccd                         0.935±0.008    0.838±0.200    0.256±0.023     3385
ccd_no_belief               0.935±0.008    0.825±0.183    0.263±0.021     3329
ccd_no_contradiction        0.934±0.007    0.834±0.188    0.264±0.015     3361
ccd_no_imagination          0.935±0.008    0.838±0.202    0.256±0.023     3385
ccd_no_magnitude            0.935±0.008    0.856±0.188    0.252±0.022     3129
ccd_no_phase                0.928±0.009    0.851±0.191    0.274±0.020     2873
ccd_no_recurrence           0.827±0.010    4.472±0.569    0.469±0.022     1689
ccd_no_revision             0.934±0.008    0.842±0.190    0.257±0.022     3384
ccd_random_phase            0.836±0.010    3.779±0.443    0.469±0.024     3385
ccd_shuffled_provenance     0.934±0.008    0.846±0.193    0.262±0.021     3385
complex_belief_rnn          0.935±0.009    0.851±0.186    0.251±0.024     3360
complex_rnn                 0.915±0.010    0.869±0.228    0.345±0.028     3048
complex_rnn_phase           0.935±0.008    0.857±0.194    0.255±0.020     3304
hybrid_ns                   0.932±0.008    0.828±0.196    0.270±0.019     1689
hybrid_ns_matched           0.935±0.007    0.822±0.196    0.264±0.020     3144
imag_complex                0.935±0.008    0.857±0.194    0.255±0.020     3304
imag_real                   0.938±0.006    0.845±0.192    0.237±0.015     3063
real_belief_rnn             0.936±0.008    0.845±0.186    0.251±0.016     1664
real_gru                    0.946±0.008    0.828±0.198    0.196±0.019     4296
real_gru_matched            0.944±0.008    0.823±0.187    0.199±0.019     3024
real_mlp                    0.624±0.012   10.074±0.767    0.000±0.000     1608
real_rnn                    0.935±0.008    0.842±0.192    0.249±0.017     1608
real_rnn_matched            0.938±0.006    0.845±0.192    0.237±0.015     3063
symbolic_belief_only        0.757±0.009    6.938±0.500    0.439±0.017        0
```

## counterfactual (explanation)
```
model                     coverage_at_k       validity      diversity   params
attn_phase                  0.950±0.017    0.904±0.075    1.000±0.000     4300
attn_real                   0.943±0.023    0.921±0.064    1.000±0.000     4268
ccd                         0.942±0.024    0.901±0.052    1.000±0.000     3813
ccd_no_belief               0.949±0.021    0.902±0.053    1.000±0.000     3729
ccd_no_contradiction        0.944±0.023    0.905±0.056    1.000±0.000     3777
ccd_no_imagination          0.942±0.024    0.901±0.052    1.000±0.000     3813
ccd_no_magnitude            0.952±0.020    0.912±0.047    1.000±0.000     3429
ccd_no_phase                0.944±0.024    0.887±0.061    1.000±0.000     3045
ccd_no_recurrence           0.757±0.080    0.905±0.073    1.000±0.000     1861
ccd_no_revision             0.942±0.024    0.901±0.052    1.000±0.000     3812
ccd_random_phase            0.934±0.028    0.830±0.084    1.000±0.000     3813
ccd_shuffled_provenance     0.948±0.021    0.904±0.054    1.000±0.000     3813
complex_belief_rnn          0.944±0.023    0.905±0.056    1.000±0.000     3776
complex_rnn                 0.949±0.026    0.896±0.054    1.000±0.000     3308
complex_rnn_phase           0.944±0.024    0.904±0.054    1.000±0.000     3692
hybrid_ns                   0.948±0.021    0.903±0.056    1.000±0.000     1861
hybrid_ns_matched           0.948±0.023    0.904±0.059    1.000±0.000     3376
imag_complex                0.944±0.024    0.904±0.054    1.000±0.000     3692
imag_real                   0.946±0.023    0.902±0.053    1.000±0.000     3255
real_belief_rnn             0.949±0.019    0.896±0.055    1.000±0.000     1824
real_gru                    0.951±0.019    0.910±0.062    1.000±0.000     4428
real_gru_matched            0.946±0.024    0.905±0.065    1.000±0.000     3333
real_mlp                    0.714±0.099    0.902±0.069    1.000±0.000     1740
real_rnn                    0.946±0.023    0.901±0.056    1.000±0.000     1740
real_rnn_matched            0.946±0.023    0.902±0.053    1.000±0.000     3255
```

## misleading (seq)
```
model                     step_accuracy pre_switch_acc mean_adaptatio   params
attn_phase                  0.976±0.003    0.992±0.003    0.399±0.055     4040
attn_real                   0.976±0.003    0.991±0.003    0.392±0.053     4008
ccd                         0.977±0.003    0.992±0.003    0.375±0.055     3385
ccd_no_belief               0.976±0.003    0.989±0.004    0.366±0.057     3329
ccd_no_contradiction        0.977±0.003    0.991±0.003    0.373±0.052     3361
ccd_no_imagination          0.977±0.003    0.992±0.003    0.375±0.055     3385
ccd_no_magnitude            0.977±0.003    0.992±0.003    0.380±0.053     3129
ccd_no_phase                0.973±0.004    0.984±0.008    0.385±0.063     2873
ccd_no_recurrence           0.954±0.007    0.997±0.003    0.606±0.099     1689
ccd_no_revision             0.976±0.007    0.990±0.013    0.380±0.051     3384
ccd_random_phase            0.938±0.005    0.980±0.006    0.711±0.086     3385
ccd_shuffled_provenance     0.977±0.003    0.991±0.003    0.378±0.043     3385
complex_belief_rnn          0.977±0.003    0.992±0.003    0.378±0.056     3360
complex_rnn                 0.963±0.013    0.972±0.019    0.437±0.077     3048
complex_rnn_phase           0.973±0.009    0.986±0.016    0.388±0.063     3304
hybrid_ns                   0.977±0.003    0.993±0.002    0.395±0.057     1689
hybrid_ns_matched           0.977±0.003    0.991±0.003    0.390±0.071     3144
imag_complex                0.973±0.009    0.986±0.016    0.388±0.063     3304
imag_real                   0.977±0.003    0.992±0.003    0.389±0.049     3063
real_belief_rnn             0.977±0.003    0.992±0.003    0.387±0.055     1664
real_gru                    0.977±0.003    0.992±0.002    0.384±0.062     4296
real_gru_matched            0.977±0.003    0.992±0.002    0.384±0.059     3024
real_mlp                    0.502±0.019    0.763±0.070   14.729±1.548     1608
real_rnn                    0.977±0.003    0.991±0.003    0.381±0.053     1608
real_rnn_matched            0.977±0.003    0.992±0.003    0.389±0.049     3063
symbolic_belief_only        0.878±0.004    0.989±0.003    2.104±0.069        0
```

## multistep (final)
```
model                          accuracy             f1            ece   params
attn_phase                  0.987±0.056    0.987±0.055    0.005±0.011     4040
attn_real                   0.950±0.126    0.945±0.139    0.028±0.052     4008
ccd                         0.992±0.015    0.992±0.014    0.097±0.123     3385
ccd_no_belief               0.804±0.247    0.800±0.259    0.025±0.028     3329
ccd_no_contradiction        0.976±0.051    0.977±0.049    0.085±0.123     3361
ccd_no_imagination          0.992±0.016    0.992±0.014    0.097±0.125     3385
ccd_no_magnitude            1.000±0.000    1.000±0.000    0.007±0.002     3129
ccd_no_phase                0.968±0.028    0.968±0.028    0.238±0.074     2873
ccd_no_recurrence           0.997±0.004    0.997±0.004    0.028±0.005     1689
ccd_no_revision             1.000±0.000    1.000±0.000    0.003±0.001     3384
ccd_random_phase            0.557±0.043    0.646±0.035    0.064±0.030     3385
ccd_shuffled_provenance     0.975±0.047    0.975±0.049    0.097±0.121     3385
complex_belief_rnn          1.000±0.000    1.000±0.000    0.003±0.001     3360
complex_rnn                 1.000±0.000    1.000±0.000    0.006±0.002     3048
complex_rnn_phase           1.000±0.000    1.000±0.000    0.003±0.000     3304
hybrid_ns                   0.593±0.127    0.594±0.134    0.054±0.029     1689
hybrid_ns_matched           0.676±0.197    0.679±0.201    0.039±0.022     3144
imag_complex                1.000±0.000    1.000±0.000    0.003±0.000     3304
imag_real                   0.730±0.253    0.740±0.247    0.031±0.032     3063
real_belief_rnn             0.825±0.220    0.829±0.216    0.022±0.020     1664
real_gru                    0.819±0.253    0.821±0.254    0.025±0.030     4296
real_gru_matched            0.685±0.239    0.689±0.245    0.034±0.030     3024
real_mlp                    0.998±0.004    0.998±0.004    0.021±0.003     1608
real_rnn                    0.707±0.246    0.720±0.238    0.034±0.027     1608
real_rnn_matched            0.730±0.253    0.740±0.247    0.031±0.032     3063
symbolic_belief_only        0.003±0.004    0.000±0.000              —        0
```

## Paired comparisons (sign-flip permutation, Holm-corrected)

| dataset | comparison | metric | mean diff | 95% CI half | p | p_holm | cohen_d |
|---|---|---|---|---|---|---|---|
| conflict | attn_phase − attn_real | accuracy | +0.0018 | ±0.0020 | 0.15 | 0.15 | +0.38 |
| conflict | attn_phase − attn_real | brier | +0.0001 | ±0.0020 | 0.94 | 0.94 | +0.02 |
| conflict | attn_phase − attn_real | ece | -0.0016 | ±0.0028 | 0.3 | 0.3 | -0.24 |
| conflict | attn_phase − attn_real | f1 | +0.0029 | ±0.0034 | 0.14 | 0.14 | +0.37 |
| conflict | attn_phase − attn_real | nll | +0.0021 | ±0.0050 | 0.42 | 0.42 | +0.19 |
| conflict | attn_phase − attn_real | precision | +0.0015 | ±0.0043 | 0.56 | 0.56 | +0.16 |
| conflict | attn_phase − attn_real | recall | +0.0041 | ±0.0056 | 0.24 | 0.24 | +0.32 |
| conflict | attn_phase − attn_real | unknown_vs_contradictory_accuracy | +0.0026 | ±0.0032 | 0.19 | 0.19 | +0.35 |
| conflict | ccd − hybrid_ns_matched | accuracy | -0.0089 | ±0.0035 | 0.0002 | 0.0002 | -1.13 |
| conflict | ccd − real_rnn_matched | accuracy | -0.0093 | ±0.0037 | 0.0001 | 0.0001 | -1.11 |
| conflict | ccd − real_gru_matched | accuracy | -0.0118 | ±0.0032 | 0.0001 | 0.0001 | -1.59 |
| conflict | ccd − ccd_no_phase | accuracy | +0.0031 | ±0.0059 | 0.36 | 0.36 | +0.23 |
| conflict | ccd − ccd_no_magnitude | accuracy | +0.0002 | ±0.0037 | 0.89 | 0.89 | +0.03 |
| conflict | ccd − ccd_no_belief | accuracy | -0.0002 | ±0.0029 | 0.9 | 0.9 | -0.03 |
| conflict | ccd − ccd_no_contradiction | accuracy | -0.0002 | ±0.0028 | 0.95 | 0.95 | -0.03 |
| conflict | ccd − ccd_no_revision | accuracy | -0.0027 | ±0.0021 | 0.037 | 0.037 | -0.55 |
| conflict | ccd − ccd_no_recurrence | accuracy | -0.0127 | ±0.0032 | 0.0001 | 0.0001 | -1.75 |
| conflict | ccd − ccd_random_phase | accuracy | +0.0680 | ±0.0094 | 0.0001 | 0.0001 | +3.16 |
| conflict | ccd − ccd_shuffled_provenance | accuracy | -0.0011 | ±0.0020 | 0.27 | 0.27 | -0.25 |
| conflict | ccd − hybrid_ns_matched | brier | +0.0114 | ±0.0051 | 0.0004 | 0.0004 | +0.97 |
| conflict | ccd − real_rnn_matched | brier | +0.0143 | ±0.0050 | 0.0001 | 0.0001 | +1.25 |
| conflict | ccd − real_gru_matched | brier | +0.0199 | ±0.0044 | 0.0001 | 0.0001 | +1.96 |
| conflict | ccd − ccd_no_phase | brier | -0.0082 | ±0.0068 | 0.011 | 0.011 | -0.53 |
| conflict | ccd − ccd_no_magnitude | brier | -0.0033 | ±0.0038 | 0.1 | 0.1 | -0.39 |
| conflict | ccd − ccd_no_belief | brier | +0.0009 | ±0.0036 | 0.63 | 0.63 | +0.11 |
| conflict | ccd − ccd_no_contradiction | brier | +0.0012 | ±0.0027 | 0.42 | 0.42 | +0.19 |
| conflict | ccd − ccd_no_revision | brier | +0.0037 | ±0.0021 | 0.0017 | 0.0017 | +0.76 |
| conflict | ccd − ccd_no_recurrence | brier | +0.0212 | ±0.0040 | 0.0001 | 0.0001 | +2.29 |
| conflict | ccd − ccd_random_phase | brier | -0.1341 | ±0.0097 | 0.0001 | 0.0001 | -6.03 |
| conflict | ccd − ccd_shuffled_provenance | brier | +0.0013 | ±0.0028 | 0.39 | 0.39 | +0.20 |
| conflict | ccd − hybrid_ns_matched | ece | +0.0053 | ±0.0088 | 0.26 | 0.26 | +0.26 |
| conflict | ccd − real_rnn_matched | ece | +0.0067 | ±0.0056 | 0.026 | 0.026 | +0.52 |
| conflict | ccd − real_gru_matched | ece | +0.0161 | ±0.0040 | 0.0001 | 0.0001 | +1.76 |
| conflict | ccd − ccd_no_phase | ece | -0.0148 | ±0.0048 | 0.0001 | 0.0001 | -1.35 |
| conflict | ccd − ccd_no_magnitude | ece | -0.0027 | ±0.0062 | 0.41 | 0.41 | -0.19 |
| conflict | ccd − ccd_no_belief | ece | +0.0006 | ±0.0047 | 0.8 | 0.8 | +0.06 |
| conflict | ccd − ccd_no_contradiction | ece | +0.0001 | ±0.0047 | 0.96 | 0.96 | +0.01 |
| conflict | ccd − ccd_no_revision | ece | +0.0015 | ±0.0046 | 0.52 | 0.52 | +0.15 |
| conflict | ccd − ccd_no_recurrence | ece | +0.0180 | ±0.0042 | 0.0001 | 0.0001 | +1.90 |
| conflict | ccd − ccd_random_phase | ece | -0.0871 | ±0.0074 | 0.0001 | 0.0001 | -5.16 |
| conflict | ccd − ccd_shuffled_provenance | ece | +0.0014 | ±0.0051 | 0.59 | 0.59 | +0.12 |
| conflict | ccd − hybrid_ns_matched | f1 | -0.0167 | ±0.0065 | 0.0001 | 0.0001 | -1.12 |
| conflict | ccd − real_rnn_matched | f1 | -0.0185 | ±0.0065 | 0.0001 | 0.0001 | -1.26 |
| conflict | ccd − real_gru_matched | f1 | -0.0215 | ±0.0055 | 0.0001 | 0.0001 | -1.71 |
| conflict | ccd − ccd_no_phase | f1 | +0.0057 | ±0.0096 | 0.27 | 0.27 | +0.26 |
| conflict | ccd − ccd_no_magnitude | f1 | -0.0001 | ±0.0071 | 0.98 | 0.98 | -0.00 |
| conflict | ccd − ccd_no_belief | f1 | -0.0004 | ±0.0049 | 0.87 | 0.87 | -0.04 |
| conflict | ccd − ccd_no_contradiction | f1 | -0.0003 | ±0.0044 | 0.89 | 0.89 | -0.03 |
| conflict | ccd − ccd_no_revision | f1 | -0.0047 | ±0.0041 | 0.038 | 0.038 | -0.50 |
| conflict | ccd − ccd_no_recurrence | f1 | -0.0232 | ±0.0057 | 0.0001 | 0.0001 | -1.78 |
| conflict | ccd − ccd_random_phase | f1 | +0.1300 | ±0.0162 | 0.0001 | 0.0001 | +3.51 |
| conflict | ccd − ccd_shuffled_provenance | f1 | -0.0032 | ±0.0031 | 0.058 | 0.058 | -0.45 |
| conflict | ccd − hybrid_ns_matched | nll | +0.0186 | ±0.0113 | 0.005 | 0.005 | +0.72 |
| conflict | ccd − real_rnn_matched | nll | +0.0236 | ±0.0104 | 0.0002 | 0.0002 | +1.00 |
| conflict | ccd − real_gru_matched | nll | +0.0387 | ±0.0086 | 0.0001 | 0.0001 | +1.97 |
| conflict | ccd − ccd_no_phase | nll | -0.0221 | ±0.0121 | 0.0007 | 0.0007 | -0.80 |
| conflict | ccd − ccd_no_magnitude | nll | -0.0063 | ±0.0081 | 0.15 | 0.15 | -0.34 |
| conflict | ccd − ccd_no_belief | nll | +0.0020 | ±0.0075 | 0.61 | 0.61 | +0.12 |
| conflict | ccd − ccd_no_contradiction | nll | +0.0039 | ±0.0056 | 0.2 | 0.2 | +0.30 |
| conflict | ccd − ccd_no_revision | nll | +0.0064 | ±0.0049 | 0.011 | 0.011 | +0.57 |
| conflict | ccd − ccd_no_recurrence | nll | +0.0453 | ±0.0070 | 0.0001 | 0.0001 | +2.84 |
| conflict | ccd − ccd_random_phase | nll | -0.2494 | ±0.0152 | 0.0001 | 0.0001 | -7.20 |
| conflict | ccd − ccd_shuffled_provenance | nll | +0.0024 | ±0.0064 | 0.5 | 0.5 | +0.17 |
| conflict | ccd − hybrid_ns_matched | precision | +0.0089 | ±0.0041 | 0.0022 | 0.0022 | +0.96 |
| conflict | ccd − real_rnn_matched | precision | +0.0009 | ±0.0030 | 0.74 | 0.74 | +0.13 |
| conflict | ccd − real_gru_matched | precision | +0.0032 | ±0.0038 | 0.25 | 0.25 | +0.36 |
| conflict | ccd − ccd_no_phase | precision | +0.0100 | ±0.0096 | 0.06 | 0.06 | +0.46 |
| conflict | ccd − ccd_no_magnitude | precision | +0.0048 | ±0.0048 | 0.13 | 0.13 | +0.44 |
| conflict | ccd − ccd_no_belief | precision | +0.0020 | ±0.0044 | 0.51 | 0.51 | +0.19 |
| conflict | ccd − ccd_no_contradiction | precision | +0.0037 | ±0.0033 | 0.12 | 0.12 | +0.48 |
| conflict | ccd − ccd_no_revision | precision | +0.0000 | ±0.0024 | 1 | 1 | +0.00 |
| conflict | ccd − ccd_no_recurrence | precision | -0.0008 | ±0.0017 | 1 | 1 | -0.22 |
| conflict | ccd − ccd_random_phase | precision | +0.1231 | ±0.0229 | 0.0001 | 0.0001 | +2.36 |
| conflict | ccd − ccd_shuffled_provenance | precision | +0.0010 | ±0.0031 | 0.74 | 0.74 | +0.14 |
| conflict | ccd − hybrid_ns_matched | recall | -0.0403 | ±0.0106 | 0.0001 | 0.0001 | -1.67 |
| conflict | ccd − real_rnn_matched | recall | -0.0362 | ±0.0127 | 0.0001 | 0.0001 | -1.25 |
| conflict | ccd − real_gru_matched | recall | -0.0443 | ±0.0104 | 0.0001 | 0.0001 | -1.87 |
| conflict | ccd − ccd_no_phase | recall | +0.0018 | ±0.0119 | 0.76 | 0.76 | +0.07 |
| conflict | ccd − ccd_no_magnitude | recall | -0.0043 | ±0.0117 | 0.52 | 0.52 | -0.16 |
| conflict | ccd − ccd_no_belief | recall | -0.0027 | ±0.0084 | 0.56 | 0.56 | -0.14 |
| conflict | ccd − ccd_no_contradiction | recall | -0.0038 | ±0.0084 | 0.38 | 0.38 | -0.20 |
| conflict | ccd − ccd_no_revision | recall | -0.0090 | ±0.0073 | 0.024 | 0.024 | -0.54 |
| conflict | ccd − ccd_no_recurrence | recall | -0.0436 | ±0.0103 | 0.0001 | 0.0001 | -1.85 |
| conflict | ccd − ccd_random_phase | recall | +0.1324 | ±0.0283 | 0.0001 | 0.0001 | +2.05 |
| conflict | ccd − ccd_shuffled_provenance | recall | -0.0069 | ±0.0055 | 0.021 | 0.021 | -0.55 |
| conflict | ccd − hybrid_ns_matched | unknown_vs_contradictory_accuracy | -0.0191 | ±0.0054 | 0.0001 | 0.0001 | -1.56 |
| conflict | ccd − real_rnn_matched | unknown_vs_contradictory_accuracy | -0.0160 | ±0.0062 | 0.0001 | 0.0001 | -1.13 |
| conflict | ccd − real_gru_matched | unknown_vs_contradictory_accuracy | -0.0222 | ±0.0050 | 0.0001 | 0.0001 | -1.94 |
| conflict | ccd − ccd_no_phase | unknown_vs_contradictory_accuracy | +0.0018 | ±0.0065 | 0.6 | 0.6 | +0.12 |
| conflict | ccd − ccd_no_magnitude | unknown_vs_contradictory_accuracy | -0.0018 | ±0.0063 | 0.62 | 0.62 | -0.13 |
| conflict | ccd − ccd_no_belief | unknown_vs_contradictory_accuracy | -0.0011 | ±0.0045 | 0.58 | 0.58 | -0.11 |
| conflict | ccd − ccd_no_contradiction | unknown_vs_contradictory_accuracy | -0.0016 | ±0.0045 | 0.54 | 0.54 | -0.16 |
| conflict | ccd − ccd_no_revision | unknown_vs_contradictory_accuracy | -0.0045 | ±0.0036 | 0.018 | 0.018 | -0.55 |
| conflict | ccd − ccd_no_recurrence | unknown_vs_contradictory_accuracy | -0.0217 | ±0.0049 | 0.0001 | 0.0001 | -1.96 |
| conflict | ccd − ccd_random_phase | unknown_vs_contradictory_accuracy | +0.0688 | ±0.0161 | 0.0001 | 0.0001 | +1.87 |
| conflict | ccd − ccd_shuffled_provenance | unknown_vs_contradictory_accuracy | -0.0032 | ±0.0029 | 0.042 | 0.042 | -0.48 |
| conflict | complex_belief_rnn − real_belief_rnn | accuracy | -0.0071 | ±0.0048 | 0.0069 | 0.0069 | -0.65 |
| conflict | complex_belief_rnn − real_belief_rnn | brier | +0.0123 | ±0.0072 | 0.001 | 0.001 | +0.75 |
| conflict | complex_belief_rnn − real_belief_rnn | ece | +0.0041 | ±0.0044 | 0.079 | 0.079 | +0.41 |
| conflict | complex_belief_rnn − real_belief_rnn | f1 | -0.0138 | ±0.0080 | 0.0003 | 0.0003 | -0.76 |
| conflict | complex_belief_rnn − real_belief_rnn | nll | +0.0188 | ±0.0146 | 0.014 | 0.014 | +0.57 |
| conflict | complex_belief_rnn − real_belief_rnn | precision | -0.0000 | ±0.0023 | 1 | 1 | -0.01 |
| conflict | complex_belief_rnn − real_belief_rnn | recall | -0.0264 | ±0.0147 | 0.0003 | 0.0003 | -0.79 |
| conflict | complex_belief_rnn − real_belief_rnn | unknown_vs_contradictory_accuracy | -0.0130 | ±0.0074 | 0.0004 | 0.0004 | -0.77 |
| conflict | complex_rnn − real_rnn_matched | accuracy | -0.0053 | ±0.0031 | 0.0031 | 0.0031 | -0.76 |
| conflict | complex_rnn − real_gru_matched | accuracy | -0.0078 | ±0.0040 | 0.0003 | 0.0003 | -0.84 |
| conflict | complex_rnn − real_rnn_matched | brier | +0.0092 | ±0.0051 | 0.001 | 0.001 | +0.80 |
| conflict | complex_rnn − real_gru_matched | brier | +0.0148 | ±0.0063 | 0.0001 | 0.0001 | +1.03 |
| conflict | complex_rnn − real_rnn_matched | ece | -0.0053 | ±0.0053 | 0.062 | 0.062 | -0.44 |
| conflict | complex_rnn − real_gru_matched | ece | +0.0041 | ±0.0031 | 0.018 | 0.018 | +0.58 |
| conflict | complex_rnn − real_rnn_matched | f1 | -0.0110 | ±0.0048 | 0.0005 | 0.0005 | -1.00 |
| conflict | complex_rnn − real_gru_matched | f1 | -0.0141 | ±0.0059 | 0.0003 | 0.0003 | -1.04 |
| conflict | complex_rnn − real_rnn_matched | nll | +0.0103 | ±0.0110 | 0.073 | 0.073 | +0.41 |
| conflict | complex_rnn − real_gru_matched | nll | +0.0254 | ±0.0123 | 0.0001 | 0.0001 | +0.91 |
| conflict | complex_rnn − real_rnn_matched | precision | -0.0023 | ±0.0043 | 0.43 | 0.43 | -0.23 |
| conflict | complex_rnn − real_gru_matched | precision | -0.0000 | ±0.0048 | 1 | 1 | -0.00 |
| conflict | complex_rnn − real_rnn_matched | recall | -0.0193 | ±0.0094 | 0.0012 | 0.0012 | -0.90 |
| conflict | complex_rnn − real_gru_matched | recall | -0.0274 | ±0.0092 | 0.0002 | 0.0002 | -1.31 |
| conflict | complex_rnn − real_rnn_matched | unknown_vs_contradictory_accuracy | -0.0076 | ±0.0043 | 0.0023 | 0.0023 | -0.76 |
| conflict | complex_rnn − real_gru_matched | unknown_vs_contradictory_accuracy | -0.0137 | ±0.0046 | 0.0002 | 0.0002 | -1.31 |
| conflict | complex_rnn_phase − real_gru_matched | accuracy | -0.0087 | ±0.0026 | 0.0001 | 0.0001 | -1.44 |
| conflict | complex_rnn_phase − real_rnn_matched | accuracy | -0.0062 | ±0.0033 | 0.0014 | 0.0014 | -0.82 |
| conflict | complex_rnn_phase − real_gru_matched | brier | +0.0154 | ±0.0042 | 0.0001 | 0.0001 | +1.59 |
| conflict | complex_rnn_phase − real_rnn_matched | brier | +0.0098 | ±0.0045 | 0.0005 | 0.0005 | +0.96 |
| conflict | complex_rnn_phase − real_gru_matched | ece | +0.0164 | ±0.0052 | 0.0002 | 0.0002 | +1.39 |
| conflict | complex_rnn_phase − real_rnn_matched | ece | +0.0070 | ±0.0059 | 0.032 | 0.032 | +0.52 |
| conflict | complex_rnn_phase − real_gru_matched | f1 | -0.0167 | ±0.0050 | 0.0001 | 0.0001 | -1.46 |
| conflict | complex_rnn_phase − real_rnn_matched | f1 | -0.0137 | ±0.0062 | 0.0006 | 0.0006 | -0.97 |
| conflict | complex_rnn_phase − real_gru_matched | nll | +0.0316 | ±0.0094 | 0.0001 | 0.0001 | +1.47 |
| conflict | complex_rnn_phase − real_rnn_matched | nll | +0.0165 | ±0.0092 | 0.0027 | 0.0027 | +0.78 |
| conflict | complex_rnn_phase − real_gru_matched | precision | +0.0012 | ±0.0054 | 0.77 | 0.77 | +0.10 |
| conflict | complex_rnn_phase − real_rnn_matched | precision | -0.0011 | ±0.0041 | 0.56 | 0.56 | -0.11 |
| conflict | complex_rnn_phase − real_gru_matched | recall | -0.0335 | ±0.0109 | 0.0001 | 0.0001 | -1.35 |
| conflict | complex_rnn_phase − real_rnn_matched | recall | -0.0254 | ±0.0119 | 0.0009 | 0.0009 | -0.94 |
| conflict | complex_rnn_phase − real_gru_matched | unknown_vs_contradictory_accuracy | -0.0171 | ±0.0056 | 0.0001 | 0.0001 | -1.35 |
| conflict | complex_rnn_phase − real_rnn_matched | unknown_vs_contradictory_accuracy | -0.0110 | ±0.0060 | 0.0015 | 0.0015 | -0.80 |
| conflict | hybrid_ns_matched − real_rnn_matched | accuracy | -0.0004 | ±0.0020 | 0.79 | 0.79 | -0.10 |
| conflict | hybrid_ns_matched − real_rnn_matched | brier | +0.0029 | ±0.0031 | 0.087 | 0.087 | +0.41 |
| conflict | hybrid_ns_matched − real_rnn_matched | ece | +0.0014 | ±0.0093 | 0.78 | 0.78 | +0.07 |
| conflict | hybrid_ns_matched − real_rnn_matched | f1 | -0.0018 | ±0.0036 | 0.33 | 0.33 | -0.23 |
| conflict | hybrid_ns_matched − real_rnn_matched | nll | +0.0049 | ±0.0091 | 0.3 | 0.3 | +0.24 |
| conflict | hybrid_ns_matched − real_rnn_matched | precision | -0.0081 | ±0.0052 | 0.0053 | 0.0053 | -0.68 |
| conflict | hybrid_ns_matched − real_rnn_matched | recall | +0.0041 | ±0.0068 | 0.31 | 0.31 | +0.26 |
| conflict | hybrid_ns_matched − real_rnn_matched | unknown_vs_contradictory_accuracy | +0.0031 | ±0.0034 | 0.12 | 0.12 | +0.39 |
| conflict | imag_complex − imag_real | accuracy | -0.0062 | ±0.0033 | 0.0014 | 0.0014 | -0.82 |
| conflict | imag_complex − imag_real | brier | +0.0098 | ±0.0045 | 0.0005 | 0.0005 | +0.96 |
| conflict | imag_complex − imag_real | ece | +0.0070 | ±0.0059 | 0.032 | 0.032 | +0.52 |
| conflict | imag_complex − imag_real | f1 | -0.0137 | ±0.0062 | 0.0006 | 0.0006 | -0.97 |
| conflict | imag_complex − imag_real | nll | +0.0165 | ±0.0092 | 0.0027 | 0.0027 | +0.78 |
| conflict | imag_complex − imag_real | precision | -0.0011 | ±0.0041 | 0.56 | 0.56 | -0.11 |
| conflict | imag_complex − imag_real | recall | -0.0254 | ±0.0119 | 0.0009 | 0.0009 | -0.94 |
| conflict | imag_complex − imag_real | unknown_vs_contradictory_accuracy | -0.0110 | ±0.0060 | 0.0015 | 0.0015 | -0.80 |
| counterfactual | attn_phase − attn_real | coverage_at_k | +0.0069 | ±0.0072 | 0.072 | 0.072 | +0.42 |
| counterfactual | attn_phase − attn_real | coverage_of_valid | -0.0126 | ±0.0157 | 0.13 | 0.13 | -0.35 |
| counterfactual | attn_phase − attn_real | hypothesis_entropy | -0.0025 | ±0.0288 | 0.86 | 0.86 | -0.04 |
| counterfactual | attn_phase − attn_real | top1_accuracy | +0.0009 | ±0.0119 | 0.91 | 0.91 | +0.03 |
| counterfactual | attn_phase − attn_real | unsupported_rate | +0.0168 | ±0.0204 | 0.12 | 0.12 | +0.36 |
| counterfactual | attn_phase − attn_real | validity | -0.0168 | ±0.0204 | 0.12 | 0.12 | -0.36 |
| counterfactual | ccd − hybrid_ns_matched | coverage_at_k | -0.0051 | ±0.0061 | 0.11 | 0.11 | -0.37 |
| counterfactual | ccd − real_rnn_matched | coverage_at_k | -0.0038 | ±0.0061 | 0.26 | 0.26 | -0.27 |
| counterfactual | ccd − real_gru_matched | coverage_at_k | -0.0031 | ±0.0069 | 0.41 | 0.41 | -0.20 |
| counterfactual | ccd − ccd_no_phase | coverage_at_k | -0.0013 | ±0.0053 | 0.58 | 0.58 | -0.11 |
| counterfactual | ccd − ccd_no_magnitude | coverage_at_k | -0.0096 | ±0.0061 | 0.0066 | 0.0066 | -0.69 |
| counterfactual | ccd − ccd_no_belief | coverage_at_k | -0.0062 | ±0.0061 | 0.046 | 0.046 | -0.45 |
| counterfactual | ccd − ccd_no_contradiction | coverage_at_k | -0.0011 | ±0.0060 | 0.73 | 0.73 | -0.08 |
| counterfactual | ccd − ccd_no_recurrence | coverage_at_k | +0.1856 | ±0.0328 | 0.0001 | 0.0001 | +2.48 |
| counterfactual | ccd − ccd_random_phase | coverage_at_k | +0.0087 | ±0.0101 | 0.11 | 0.11 | +0.38 |
| counterfactual | ccd − ccd_shuffled_provenance | coverage_at_k | -0.0053 | ±0.0050 | 0.046 | 0.046 | -0.47 |
| counterfactual | ccd − hybrid_ns_matched | coverage_of_valid | -0.0037 | ±0.0079 | 0.37 | 0.37 | -0.20 |
| counterfactual | ccd − real_rnn_matched | coverage_of_valid | -0.0017 | ±0.0068 | 0.62 | 0.62 | -0.11 |
| counterfactual | ccd − real_gru_matched | coverage_of_valid | -0.0042 | ±0.0169 | 0.64 | 0.64 | -0.11 |
| counterfactual | ccd − ccd_no_phase | coverage_of_valid | +0.0104 | ±0.0090 | 0.035 | 0.035 | +0.51 |
| counterfactual | ccd − ccd_no_magnitude | coverage_of_valid | -0.0101 | ±0.0058 | 0.0024 | 0.0024 | -0.76 |
| counterfactual | ccd − ccd_no_belief | coverage_of_valid | -0.0016 | ±0.0061 | 0.62 | 0.62 | -0.12 |
| counterfactual | ccd − ccd_no_contradiction | coverage_of_valid | -0.0036 | ±0.0065 | 0.31 | 0.31 | -0.24 |
| counterfactual | ccd − ccd_no_recurrence | coverage_of_valid | -0.0034 | ±0.0204 | 0.74 | 0.74 | -0.07 |
| counterfactual | ccd − ccd_random_phase | coverage_of_valid | +0.0513 | ±0.0152 | 0.0001 | 0.0001 | +1.48 |
| counterfactual | ccd − ccd_shuffled_provenance | coverage_of_valid | -0.0017 | ±0.0035 | 0.36 | 0.36 | -0.21 |
| counterfactual | ccd − hybrid_ns_matched | hypothesis_entropy | -0.0431 | ±0.0257 | 0.0041 | 0.0041 | -0.73 |
| counterfactual | ccd − real_rnn_matched | hypothesis_entropy | -0.0088 | ±0.0279 | 0.56 | 0.56 | -0.14 |
| counterfactual | ccd − real_gru_matched | hypothesis_entropy | +0.0238 | ±0.0229 | 0.055 | 0.055 | +0.46 |
| counterfactual | ccd − ccd_no_phase | hypothesis_entropy | -0.0451 | ±0.0268 | 0.0046 | 0.0046 | -0.74 |
| counterfactual | ccd − ccd_no_magnitude | hypothesis_entropy | +0.0252 | ±0.0234 | 0.047 | 0.047 | +0.47 |
| counterfactual | ccd − ccd_no_belief | hypothesis_entropy | +0.0183 | ±0.0231 | 0.14 | 0.14 | +0.35 |
| counterfactual | ccd − ccd_no_contradiction | hypothesis_entropy | +0.0150 | ±0.0211 | 0.19 | 0.19 | +0.31 |
| counterfactual | ccd − ccd_no_recurrence | hypothesis_entropy | -0.6914 | ±0.0703 | 0.0001 | 0.0001 | -4.31 |
| counterfactual | ccd − ccd_random_phase | hypothesis_entropy | -0.1002 | ±0.0463 | 0.0002 | 0.0002 | -0.95 |
| counterfactual | ccd − ccd_shuffled_provenance | hypothesis_entropy | +0.0277 | ±0.0242 | 0.038 | 0.038 | +0.50 |
| counterfactual | ccd − hybrid_ns_matched | top1_accuracy | -0.0031 | ±0.0067 | 0.37 | 0.37 | -0.20 |
| counterfactual | ccd − real_rnn_matched | top1_accuracy | -0.0036 | ±0.0058 | 0.26 | 0.26 | -0.27 |
| counterfactual | ccd − real_gru_matched | top1_accuracy | +0.0080 | ±0.0090 | 0.11 | 0.11 | +0.39 |
| counterfactual | ccd − ccd_no_phase | top1_accuracy | -0.0042 | ±0.0078 | 0.32 | 0.32 | -0.24 |
| counterfactual | ccd − ccd_no_magnitude | top1_accuracy | -0.0020 | ±0.0076 | 0.63 | 0.63 | -0.11 |
| counterfactual | ccd − ccd_no_belief | top1_accuracy | -0.0053 | ±0.0058 | 0.098 | 0.098 | -0.40 |
| counterfactual | ccd − ccd_no_contradiction | top1_accuracy | -0.0013 | ±0.0046 | 0.56 | 0.56 | -0.13 |
| counterfactual | ccd − ccd_no_recurrence | top1_accuracy | +0.2516 | ±0.0372 | 0.0001 | 0.0001 | +2.96 |
| counterfactual | ccd − ccd_random_phase | top1_accuracy | +0.0196 | ±0.0152 | 0.017 | 0.017 | +0.57 |
| counterfactual | ccd − ccd_shuffled_provenance | top1_accuracy | -0.0047 | ±0.0061 | 0.14 | 0.14 | -0.33 |
| counterfactual | ccd − hybrid_ns_matched | unsupported_rate | +0.0036 | ±0.0107 | 0.53 | 0.53 | +0.15 |
| counterfactual | ccd − real_rnn_matched | unsupported_rate | +0.0011 | ±0.0082 | 0.79 | 0.79 | +0.06 |
| counterfactual | ccd − real_gru_matched | unsupported_rate | +0.0048 | ±0.0201 | 0.65 | 0.65 | +0.10 |
| counterfactual | ccd − ccd_no_phase | unsupported_rate | -0.0137 | ±0.0112 | 0.029 | 0.029 | -0.53 |
| counterfactual | ccd − ccd_no_magnitude | unsupported_rate | +0.0116 | ±0.0066 | 0.0025 | 0.0025 | +0.76 |
| counterfactual | ccd − ccd_no_belief | unsupported_rate | +0.0017 | ±0.0078 | 0.69 | 0.69 | +0.09 |
| counterfactual | ccd − ccd_no_contradiction | unsupported_rate | +0.0044 | ±0.0087 | 0.35 | 0.35 | +0.22 |
| counterfactual | ccd − ccd_no_recurrence | unsupported_rate | +0.0047 | ±0.0244 | 0.71 | 0.71 | +0.08 |
| counterfactual | ccd − ccd_random_phase | unsupported_rate | -0.0704 | ±0.0179 | 0.0001 | 0.0001 | -1.72 |
| counterfactual | ccd − ccd_shuffled_provenance | unsupported_rate | +0.0030 | ±0.0046 | 0.24 | 0.24 | +0.29 |
| counterfactual | ccd − hybrid_ns_matched | validity | -0.0036 | ±0.0107 | 0.53 | 0.53 | -0.15 |
| counterfactual | ccd − real_rnn_matched | validity | -0.0011 | ±0.0082 | 0.79 | 0.79 | -0.06 |
| counterfactual | ccd − real_gru_matched | validity | -0.0048 | ±0.0201 | 0.65 | 0.65 | -0.10 |
| counterfactual | ccd − ccd_no_phase | validity | +0.0137 | ±0.0112 | 0.029 | 0.029 | +0.53 |
| counterfactual | ccd − ccd_no_magnitude | validity | -0.0116 | ±0.0066 | 0.0025 | 0.0025 | -0.76 |
| counterfactual | ccd − ccd_no_belief | validity | -0.0017 | ±0.0078 | 0.69 | 0.69 | -0.09 |
| counterfactual | ccd − ccd_no_contradiction | validity | -0.0044 | ±0.0087 | 0.35 | 0.35 | -0.22 |
| counterfactual | ccd − ccd_no_recurrence | validity | -0.0047 | ±0.0244 | 0.71 | 0.71 | -0.08 |
| counterfactual | ccd − ccd_random_phase | validity | +0.0704 | ±0.0179 | 0.0001 | 0.0001 | +1.72 |
| counterfactual | ccd − ccd_shuffled_provenance | validity | -0.0030 | ±0.0046 | 0.24 | 0.24 | -0.29 |
| counterfactual | complex_belief_rnn − real_belief_rnn | coverage_at_k | -0.0051 | ±0.0073 | 0.19 | 0.19 | -0.31 |
| counterfactual | complex_belief_rnn − real_belief_rnn | coverage_of_valid | +0.0053 | ±0.0138 | 0.46 | 0.46 | +0.17 |
| counterfactual | complex_belief_rnn − real_belief_rnn | hypothesis_entropy | -0.0434 | ±0.0177 | 0.0004 | 0.0004 | -1.07 |
| counterfactual | complex_belief_rnn − real_belief_rnn | top1_accuracy | -0.0058 | ±0.0076 | 0.16 | 0.16 | -0.33 |
| counterfactual | complex_belief_rnn − real_belief_rnn | unsupported_rate | -0.0087 | ±0.0169 | 0.33 | 0.33 | -0.22 |
| counterfactual | complex_belief_rnn − real_belief_rnn | validity | +0.0087 | ±0.0169 | 0.33 | 0.33 | +0.22 |
| counterfactual | complex_rnn − real_rnn_matched | coverage_at_k | +0.0027 | ±0.0074 | 0.51 | 0.51 | +0.16 |
| counterfactual | complex_rnn − real_gru_matched | coverage_at_k | +0.0033 | ±0.0065 | 0.33 | 0.33 | +0.22 |
| counterfactual | complex_rnn − real_rnn_matched | coverage_of_valid | -0.0041 | ±0.0095 | 0.41 | 0.41 | -0.19 |
| counterfactual | complex_rnn − real_gru_matched | coverage_of_valid | -0.0065 | ±0.0199 | 0.54 | 0.54 | -0.14 |
| counterfactual | complex_rnn − real_rnn_matched | hypothesis_entropy | -0.0523 | ±0.0171 | 0.0001 | 0.0001 | -1.34 |
| counterfactual | complex_rnn − real_gru_matched | hypothesis_entropy | -0.0197 | ±0.0201 | 0.067 | 0.067 | -0.43 |
| counterfactual | complex_rnn − real_rnn_matched | top1_accuracy | -0.0000 | ±0.0060 | 1 | 1 | -0.00 |
| counterfactual | complex_rnn − real_gru_matched | top1_accuracy | +0.0116 | ±0.0099 | 0.037 | 0.037 | +0.51 |
| counterfactual | complex_rnn − real_rnn_matched | unsupported_rate | +0.0054 | ±0.0134 | 0.44 | 0.44 | +0.18 |
| counterfactual | complex_rnn − real_gru_matched | unsupported_rate | +0.0091 | ±0.0245 | 0.48 | 0.48 | +0.16 |
| counterfactual | complex_rnn − real_rnn_matched | validity | -0.0054 | ±0.0134 | 0.44 | 0.44 | -0.18 |
| counterfactual | complex_rnn − real_gru_matched | validity | -0.0091 | ±0.0245 | 0.48 | 0.48 | -0.16 |
| counterfactual | complex_rnn_phase − real_gru_matched | coverage_at_k | -0.0018 | ±0.0068 | 0.65 | 0.65 | -0.11 |
| counterfactual | complex_rnn_phase − real_rnn_matched | coverage_at_k | -0.0024 | ±0.0075 | 0.55 | 0.55 | -0.14 |
| counterfactual | complex_rnn_phase − real_gru_matched | coverage_of_valid | -0.0017 | ±0.0172 | 0.85 | 0.85 | -0.04 |
| counterfactual | complex_rnn_phase − real_rnn_matched | coverage_of_valid | +0.0008 | ±0.0062 | 0.81 | 0.81 | +0.05 |
| counterfactual | complex_rnn_phase − real_gru_matched | hypothesis_entropy | +0.0314 | ±0.0241 | 0.02 | 0.02 | +0.57 |
| counterfactual | complex_rnn_phase − real_rnn_matched | hypothesis_entropy | -0.0012 | ±0.0222 | 0.91 | 0.91 | -0.02 |
| counterfactual | complex_rnn_phase − real_gru_matched | top1_accuracy | +0.0089 | ±0.0112 | 0.15 | 0.15 | +0.35 |
| counterfactual | complex_rnn_phase − real_rnn_matched | top1_accuracy | -0.0027 | ±0.0075 | 0.49 | 0.49 | -0.16 |
| counterfactual | complex_rnn_phase − real_gru_matched | unsupported_rate | +0.0014 | ±0.0203 | 0.88 | 0.88 | +0.03 |
| counterfactual | complex_rnn_phase − real_rnn_matched | unsupported_rate | -0.0022 | ±0.0075 | 0.59 | 0.59 | -0.13 |
| counterfactual | complex_rnn_phase − real_gru_matched | validity | -0.0014 | ±0.0203 | 0.88 | 0.88 | -0.03 |
| counterfactual | complex_rnn_phase − real_rnn_matched | validity | +0.0022 | ±0.0075 | 0.59 | 0.59 | +0.13 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | coverage_at_k | +0.0013 | ±0.0070 | 0.73 | 0.73 | +0.08 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | coverage_of_valid | +0.0019 | ±0.0100 | 0.71 | 0.71 | +0.08 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | hypothesis_entropy | +0.0343 | ±0.0212 | 0.0048 | 0.0048 | +0.71 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | top1_accuracy | -0.0004 | ±0.0067 | 0.92 | 0.92 | -0.03 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | unsupported_rate | -0.0024 | ±0.0129 | 0.72 | 0.72 | -0.08 |
| counterfactual | hybrid_ns_matched − real_rnn_matched | validity | +0.0024 | ±0.0129 | 0.72 | 0.72 | +0.08 |
| counterfactual | imag_complex − imag_real | coverage_at_k | -0.0024 | ±0.0075 | 0.55 | 0.55 | -0.14 |
| counterfactual | imag_complex − imag_real | coverage_of_valid | +0.0008 | ±0.0062 | 0.81 | 0.81 | +0.05 |
| counterfactual | imag_complex − imag_real | hypothesis_entropy | -0.0012 | ±0.0222 | 0.91 | 0.91 | -0.02 |
| counterfactual | imag_complex − imag_real | top1_accuracy | -0.0027 | ±0.0075 | 0.49 | 0.49 | -0.16 |
| counterfactual | imag_complex − imag_real | unsupported_rate | -0.0022 | ±0.0075 | 0.59 | 0.59 | -0.13 |
| counterfactual | imag_complex − imag_real | validity | +0.0022 | ±0.0075 | 0.59 | 0.59 | +0.13 |
| misleading | attn_phase − attn_real | mean_adaptation_latency | +0.0067 | ±0.0089 | 0.17 | 0.17 | +0.33 |
| misleading | attn_phase − attn_real | pre_switch_accuracy | +0.0009 | ±0.0012 | 0.14 | 0.14 | +0.33 |
| misleading | attn_phase − attn_real | step_accuracy | +0.0000 | ±0.0007 | 0.93 | 0.93 | +0.02 |
| misleading | attn_phase − attn_real | unnecessary_change_rate | -0.0004 | ±0.0097 | 0.95 | 0.95 | -0.02 |
| misleading | ccd − hybrid_ns_matched | conflict_resolution_accuracy | -0.0007 | ±0.0011 | 0.5 | 0.5 | -0.26 |
| misleading | ccd − real_rnn_matched | conflict_resolution_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | ccd − real_gru_matched | conflict_resolution_accuracy | -0.0011 | ±0.0011 | 0.12 | 0.12 | -0.45 |
| misleading | ccd − ccd_no_phase | conflict_resolution_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | ccd − ccd_no_magnitude | conflict_resolution_accuracy | -0.0004 | ±0.0006 | 0.5 | 0.5 | -0.32 |
| misleading | ccd − ccd_no_belief | conflict_resolution_accuracy | -0.0002 | ±0.0004 | 1 | 1 | -0.22 |
| misleading | ccd − ccd_no_contradiction | conflict_resolution_accuracy | -0.0007 | ±0.0007 | 0.25 | 0.25 | -0.41 |
| misleading | ccd − ccd_no_revision | conflict_resolution_accuracy | -0.0002 | ±0.0004 | 1 | 1 | -0.22 |
| misleading | ccd − ccd_no_recurrence | conflict_resolution_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | ccd − ccd_random_phase | conflict_resolution_accuracy | +0.0007 | ±0.0013 | 0.34 | 0.34 | +0.22 |
| misleading | ccd − ccd_shuffled_provenance | conflict_resolution_accuracy | -0.0004 | ±0.0006 | 0.5 | 0.5 | -0.32 |
| misleading | ccd − hybrid_ns_matched | final_accuracy | -0.0007 | ±0.0011 | 0.5 | 0.5 | -0.26 |
| misleading | ccd − real_rnn_matched | final_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | ccd − real_gru_matched | final_accuracy | -0.0011 | ±0.0011 | 0.12 | 0.12 | -0.45 |
| misleading | ccd − ccd_no_phase | final_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | ccd − ccd_no_magnitude | final_accuracy | -0.0004 | ±0.0006 | 0.5 | 0.5 | -0.32 |
| misleading | ccd − ccd_no_belief | final_accuracy | -0.0002 | ±0.0004 | 1 | 1 | -0.22 |
| misleading | ccd − ccd_no_contradiction | final_accuracy | -0.0007 | ±0.0007 | 0.25 | 0.25 | -0.41 |
| misleading | ccd − ccd_no_revision | final_accuracy | -0.0002 | ±0.0004 | 1 | 1 | -0.22 |
| misleading | ccd − ccd_no_recurrence | final_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | ccd − ccd_random_phase | final_accuracy | +0.0007 | ±0.0013 | 0.54 | 0.54 | +0.22 |
| misleading | ccd − ccd_shuffled_provenance | final_accuracy | -0.0004 | ±0.0006 | 0.5 | 0.5 | -0.32 |
| misleading | ccd − hybrid_ns_matched | mean_adaptation_latency | -0.0156 | ±0.0151 | 0.054 | 0.054 | -0.45 |
| misleading | ccd − real_rnn_matched | mean_adaptation_latency | -0.0142 | ±0.0127 | 0.034 | 0.034 | -0.49 |
| misleading | ccd − real_gru_matched | mean_adaptation_latency | -0.0093 | ±0.0087 | 0.057 | 0.057 | -0.47 |
| misleading | ccd − ccd_no_phase | mean_adaptation_latency | -0.0100 | ±0.0159 | 0.26 | 0.26 | -0.28 |
| misleading | ccd − ccd_no_magnitude | mean_adaptation_latency | -0.0058 | ±0.0094 | 0.26 | 0.26 | -0.27 |
| misleading | ccd − ccd_no_belief | mean_adaptation_latency | +0.0082 | ±0.0101 | 0.14 | 0.14 | +0.36 |
| misleading | ccd − ccd_no_contradiction | mean_adaptation_latency | +0.0020 | ±0.0064 | 0.54 | 0.54 | +0.14 |
| misleading | ccd − ccd_no_revision | mean_adaptation_latency | -0.0056 | ±0.0089 | 0.25 | 0.25 | -0.27 |
| misleading | ccd − ccd_no_recurrence | mean_adaptation_latency | -0.2313 | ±0.0368 | 0.0001 | 0.0001 | -2.75 |
| misleading | ccd − ccd_random_phase | mean_adaptation_latency | -0.3364 | ±0.0359 | 0.0001 | 0.0001 | -4.11 |
| misleading | ccd − ccd_shuffled_provenance | mean_adaptation_latency | -0.0031 | ±0.0092 | 0.54 | 0.54 | -0.15 |
| misleading | ccd − hybrid_ns_matched | pre_switch_accuracy | +0.0006 | ±0.0018 | 0.53 | 0.53 | +0.14 |
| misleading | ccd − real_rnn_matched | pre_switch_accuracy | +0.0001 | ±0.0013 | 0.94 | 0.94 | +0.02 |
| misleading | ccd − real_gru_matched | pre_switch_accuracy | -0.0007 | ±0.0011 | 0.19 | 0.19 | -0.30 |
| misleading | ccd − ccd_no_phase | pre_switch_accuracy | +0.0078 | ±0.0034 | 0.0003 | 0.0003 | +1.01 |
| misleading | ccd − ccd_no_magnitude | pre_switch_accuracy | -0.0003 | ±0.0014 | 0.71 | 0.71 | -0.09 |
| misleading | ccd − ccd_no_belief | pre_switch_accuracy | +0.0025 | ±0.0020 | 0.026 | 0.026 | +0.54 |
| misleading | ccd − ccd_no_contradiction | pre_switch_accuracy | +0.0007 | ±0.0013 | 0.26 | 0.26 | +0.25 |
| misleading | ccd − ccd_no_revision | pre_switch_accuracy | +0.0018 | ±0.0055 | 0.94 | 0.94 | +0.15 |
| misleading | ccd − ccd_no_recurrence | pre_switch_accuracy | -0.0050 | ±0.0021 | 0.0008 | 0.0008 | -1.04 |
| misleading | ccd − ccd_random_phase | pre_switch_accuracy | +0.0120 | ±0.0030 | 0.0001 | 0.0001 | +1.76 |
| misleading | ccd − ccd_shuffled_provenance | pre_switch_accuracy | +0.0002 | ±0.0014 | 0.74 | 0.74 | +0.08 |
| misleading | ccd − hybrid_ns_matched | step_accuracy | +0.0001 | ±0.0008 | 0.83 | 0.83 | +0.05 |
| misleading | ccd − real_rnn_matched | step_accuracy | -0.0000 | ±0.0008 | 0.95 | 0.95 | -0.02 |
| misleading | ccd − real_gru_matched | step_accuracy | -0.0005 | ±0.0008 | 0.22 | 0.22 | -0.28 |
| misleading | ccd − ccd_no_phase | step_accuracy | +0.0038 | ±0.0016 | 0.0002 | 0.0002 | +1.03 |
| misleading | ccd − ccd_no_magnitude | step_accuracy | +0.0001 | ±0.0006 | 0.85 | 0.85 | +0.05 |
| misleading | ccd − ccd_no_belief | step_accuracy | +0.0009 | ±0.0008 | 0.046 | 0.046 | +0.48 |
| misleading | ccd − ccd_no_contradiction | step_accuracy | +0.0001 | ±0.0006 | 0.78 | 0.78 | +0.06 |
| misleading | ccd − ccd_no_revision | step_accuracy | +0.0009 | ±0.0026 | 0.97 | 0.97 | +0.15 |
| misleading | ccd − ccd_no_recurrence | step_accuracy | +0.0225 | ±0.0028 | 0.0001 | 0.0001 | +3.47 |
| misleading | ccd − ccd_random_phase | step_accuracy | +0.0390 | ±0.0025 | 0.0001 | 0.0001 | +6.92 |
| misleading | ccd − ccd_shuffled_provenance | step_accuracy | +0.0003 | ±0.0006 | 0.4 | 0.4 | +0.20 |
| misleading | ccd − hybrid_ns_matched | unnecessary_change_rate | +0.0039 | ±0.0101 | 0.48 | 0.48 | +0.17 |
| misleading | ccd − real_rnn_matched | unnecessary_change_rate | +0.0028 | ±0.0117 | 0.64 | 0.64 | +0.11 |
| misleading | ccd − real_gru_matched | unnecessary_change_rate | +0.0112 | ±0.0104 | 0.047 | 0.047 | +0.47 |
| misleading | ccd − ccd_no_phase | unnecessary_change_rate | -0.0595 | ±0.0224 | 0.0001 | 0.0001 | -1.17 |
| misleading | ccd − ccd_no_magnitude | unnecessary_change_rate | -0.0020 | ±0.0123 | 0.77 | 0.77 | -0.07 |
| misleading | ccd − ccd_no_belief | unnecessary_change_rate | -0.0179 | ±0.0127 | 0.011 | 0.011 | -0.62 |
| misleading | ccd − ccd_no_contradiction | unnecessary_change_rate | -0.0042 | ±0.0106 | 0.44 | 0.44 | -0.17 |
| misleading | ccd − ccd_no_revision | unnecessary_change_rate | -0.0073 | ±0.0267 | 0.96 | 0.96 | -0.12 |
| misleading | ccd − ccd_no_recurrence | unnecessary_change_rate | -0.2181 | ±0.0189 | 0.0001 | 0.0001 | -5.06 |
| misleading | ccd − ccd_random_phase | unnecessary_change_rate | -0.3027 | ±0.0203 | 0.0001 | 0.0001 | -6.52 |
| misleading | ccd − ccd_shuffled_provenance | unnecessary_change_rate | -0.0067 | ±0.0087 | 0.15 | 0.15 | -0.34 |
| misleading | complex_belief_rnn − real_belief_rnn | conflict_resolution_accuracy | -0.0004 | ±0.0006 | 0.49 | 0.49 | -0.32 |
| misleading | complex_belief_rnn − real_belief_rnn | final_accuracy | -0.0004 | ±0.0006 | 0.49 | 0.49 | -0.32 |
| misleading | complex_belief_rnn − real_belief_rnn | mean_adaptation_latency | -0.0084 | ±0.0085 | 0.063 | 0.063 | -0.43 |
| misleading | complex_belief_rnn − real_belief_rnn | pre_switch_accuracy | +0.0001 | ±0.0012 | 0.83 | 0.83 | +0.05 |
| misleading | complex_belief_rnn − real_belief_rnn | step_accuracy | +0.0001 | ±0.0005 | 0.57 | 0.57 | +0.13 |
| misleading | complex_belief_rnn − real_belief_rnn | unnecessary_change_rate | +0.0023 | ±0.0090 | 0.62 | 0.62 | +0.11 |
| misleading | complex_rnn − real_rnn_matched | conflict_resolution_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | complex_rnn − real_gru_matched | conflict_resolution_accuracy | -0.0011 | ±0.0011 | 0.12 | 0.12 | -0.45 |
| misleading | complex_rnn − real_rnn_matched | final_accuracy | -0.0009 | ±0.0012 | 0.3 | 0.3 | -0.32 |
| misleading | complex_rnn − real_gru_matched | final_accuracy | -0.0011 | ±0.0011 | 0.12 | 0.12 | -0.45 |
| misleading | complex_rnn − real_rnn_matched | mean_adaptation_latency | +0.0480 | ±0.0372 | 0.023 | 0.023 | +0.57 |
| misleading | complex_rnn − real_gru_matched | mean_adaptation_latency | +0.0529 | ±0.0360 | 0.0087 | 0.0087 | +0.64 |
| misleading | complex_rnn − real_rnn_matched | pre_switch_accuracy | -0.0192 | ±0.0082 | 0.0002 | 0.0002 | -1.03 |
| misleading | complex_rnn − real_gru_matched | pre_switch_accuracy | -0.0200 | ±0.0082 | 0.0001 | 0.0001 | -1.07 |
| misleading | complex_rnn − real_rnn_matched | step_accuracy | -0.0135 | ±0.0057 | 0.0001 | 0.0001 | -1.03 |
| misleading | complex_rnn − real_gru_matched | step_accuracy | -0.0140 | ±0.0058 | 0.0001 | 0.0001 | -1.05 |
| misleading | complex_rnn − real_rnn_matched | unnecessary_change_rate | +0.1687 | ±0.0573 | 0.0001 | 0.0001 | +1.29 |
| misleading | complex_rnn − real_gru_matched | unnecessary_change_rate | +0.1771 | ±0.0593 | 0.0001 | 0.0001 | +1.31 |
| misleading | complex_rnn_phase − real_gru_matched | conflict_resolution_accuracy | -0.0009 | ±0.0010 | 0.24 | 0.24 | -0.38 |
| misleading | complex_rnn_phase − real_rnn_matched | conflict_resolution_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | complex_rnn_phase − real_gru_matched | final_accuracy | -0.0009 | ±0.0010 | 0.24 | 0.24 | -0.38 |
| misleading | complex_rnn_phase − real_rnn_matched | final_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | complex_rnn_phase − real_gru_matched | mean_adaptation_latency | +0.0040 | ±0.0275 | 0.9 | 0.9 | +0.06 |
| misleading | complex_rnn_phase − real_rnn_matched | mean_adaptation_latency | -0.0009 | ±0.0257 | 0.97 | 0.97 | -0.02 |
| misleading | complex_rnn_phase − real_gru_matched | pre_switch_accuracy | -0.0068 | ±0.0069 | 0.01 | 0.01 | -0.43 |
| misleading | complex_rnn_phase − real_rnn_matched | pre_switch_accuracy | -0.0060 | ±0.0071 | 0.051 | 0.051 | -0.37 |
| misleading | complex_rnn_phase − real_gru_matched | step_accuracy | -0.0042 | ±0.0042 | 0.0015 | 0.0015 | -0.44 |
| misleading | complex_rnn_phase − real_rnn_matched | step_accuracy | -0.0037 | ±0.0041 | 0.0066 | 0.0066 | -0.40 |
| misleading | complex_rnn_phase − real_gru_matched | unnecessary_change_rate | +0.0510 | ±0.0463 | 0.003 | 0.003 | +0.48 |
| misleading | complex_rnn_phase − real_rnn_matched | unnecessary_change_rate | +0.0426 | ±0.0446 | 0.017 | 0.017 | +0.42 |
| misleading | hybrid_ns_matched − real_rnn_matched | conflict_resolution_accuracy | -0.0002 | ±0.0008 | 1 | 1 | -0.13 |
| misleading | hybrid_ns_matched − real_rnn_matched | final_accuracy | -0.0002 | ±0.0008 | 1 | 1 | -0.13 |
| misleading | hybrid_ns_matched − real_rnn_matched | mean_adaptation_latency | +0.0013 | ±0.0217 | 0.94 | 0.94 | +0.03 |
| misleading | hybrid_ns_matched − real_rnn_matched | pre_switch_accuracy | -0.0005 | ±0.0017 | 0.56 | 0.56 | -0.13 |
| misleading | hybrid_ns_matched − real_rnn_matched | step_accuracy | -0.0001 | ±0.0006 | 0.69 | 0.69 | -0.09 |
| misleading | hybrid_ns_matched − real_rnn_matched | unnecessary_change_rate | -0.0011 | ±0.0088 | 0.81 | 0.81 | -0.05 |
| misleading | imag_complex − imag_real | conflict_resolution_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | imag_complex − imag_real | final_accuracy | -0.0007 | ±0.0011 | 0.49 | 0.49 | -0.26 |
| misleading | imag_complex − imag_real | mean_adaptation_latency | -0.0009 | ±0.0257 | 0.97 | 0.97 | -0.02 |
| misleading | imag_complex − imag_real | pre_switch_accuracy | -0.0060 | ±0.0071 | 0.051 | 0.051 | -0.37 |
| misleading | imag_complex − imag_real | step_accuracy | -0.0037 | ±0.0041 | 0.0066 | 0.0066 | -0.40 |
| misleading | imag_complex − imag_real | unnecessary_change_rate | +0.0426 | ±0.0446 | 0.017 | 0.017 | +0.42 |
| multistep | attn_phase − attn_real | accuracy | +0.0376 | ±0.0621 | 0.25 | 0.25 | +0.26 |
| multistep | attn_phase − attn_real | brier | -0.0524 | ±0.0754 | 0.13 | 0.13 | -0.30 |
| multistep | attn_phase − attn_real | ece | -0.0231 | ±0.0232 | 0.072 | 0.072 | -0.44 |
| multistep | attn_phase − attn_real | f1 | +0.0420 | ±0.0676 | 0.25 | 0.25 | +0.27 |
| multistep | attn_phase − attn_real | nll | -0.0761 | ±0.1037 | 0.13 | 0.13 | -0.32 |
| multistep | attn_phase − attn_real | precision | +0.0378 | ±0.0630 | 0.37 | 0.37 | +0.26 |
| multistep | attn_phase − attn_real | recall | +0.0459 | ±0.0718 | 0.25 | 0.25 | +0.28 |
| multistep | attn_phase − attn_real | unknown_vs_contradictory_accuracy | +0.0459 | ±0.0718 | 0.25 | 0.25 | +0.28 |
| multistep | ccd − hybrid_ns_matched | accuracy | +0.3160 | ±0.0842 | 0.0001 | 0.0001 | +1.64 |
| multistep | ccd − real_rnn_matched | accuracy | +0.2624 | ±0.1113 | 0.0008 | 0.0008 | +1.03 |
| multistep | ccd − real_gru_matched | accuracy | +0.3069 | ±0.1043 | 0.0005 | 0.0005 | +1.29 |
| multistep | ccd − ccd_no_phase | accuracy | +0.0242 | ±0.0136 | 0.003 | 0.003 | +0.78 |
| multistep | ccd − ccd_no_magnitude | accuracy | -0.0080 | ±0.0068 | 0.029 | 0.029 | -0.52 |
| multistep | ccd − ccd_no_belief | accuracy | +0.1880 | ±0.1084 | 0.0054 | 0.0054 | +0.76 |
| multistep | ccd − ccd_no_contradiction | accuracy | +0.0156 | ±0.0210 | 0.15 | 0.15 | +0.33 |
| multistep | ccd − ccd_no_revision | accuracy | -0.0080 | ±0.0068 | 0.029 | 0.029 | -0.52 |
| multistep | ccd − ccd_no_recurrence | accuracy | -0.0053 | ±0.0072 | 0.17 | 0.17 | -0.32 |
| multistep | ccd − ccd_random_phase | accuracy | +0.4349 | ±0.0201 | 0.0001 | 0.0001 | +9.47 |
| multistep | ccd − ccd_shuffled_provenance | accuracy | +0.0167 | ±0.0185 | 0.09 | 0.09 | +0.39 |
| multistep | ccd − hybrid_ns_matched | brier | -0.3009 | ±0.0869 | 0.0001 | 0.0001 | -1.52 |
| multistep | ccd − real_rnn_matched | brier | -0.2135 | ±0.1127 | 0.0013 | 0.0013 | -0.83 |
| multistep | ccd − real_gru_matched | brier | -0.2626 | ±0.1083 | 0.0007 | 0.0007 | -1.06 |
| multistep | ccd − ccd_no_phase | brier | -0.1139 | ±0.0505 | 0.0012 | 0.0012 | -0.99 |
| multistep | ccd − ccd_no_magnitude | brier | +0.0648 | ±0.0412 | 0.0022 | 0.0022 | +0.69 |
| multistep | ccd − ccd_no_belief | brier | -0.1375 | ±0.1233 | 0.037 | 0.037 | -0.49 |
| multistep | ccd − ccd_no_contradiction | brier | -0.0167 | ±0.0617 | 0.63 | 0.63 | -0.12 |
| multistep | ccd − ccd_no_revision | brier | +0.0649 | ±0.0412 | 0.0001 | 0.0001 | +0.69 |
| multistep | ccd − ccd_no_recurrence | brier | +0.0573 | ±0.0413 | 0.016 | 0.016 | +0.61 |
| multistep | ccd − ccd_random_phase | brier | -0.4266 | ±0.0402 | 0.0001 | 0.0001 | -4.66 |
| multistep | ccd − ccd_shuffled_provenance | brier | -0.0244 | ±0.0409 | 0.28 | 0.28 | -0.26 |
| multistep | ccd − hybrid_ns_matched | ece | +0.0582 | ±0.0543 | 0.051 | 0.051 | +0.47 |
| multistep | ccd − real_rnn_matched | ece | +0.0663 | ±0.0493 | 0.015 | 0.015 | +0.59 |
| multistep | ccd − real_gru_matched | ece | +0.0626 | ±0.0535 | 0.034 | 0.034 | +0.51 |
| multistep | ccd − ccd_no_phase | ece | -0.1415 | ±0.0650 | 0.0016 | 0.0016 | -0.95 |
| multistep | ccd − ccd_no_magnitude | ece | +0.0902 | ±0.0547 | 0.0042 | 0.0042 | +0.72 |
| multistep | ccd − ccd_no_belief | ece | +0.0723 | ±0.0583 | 0.023 | 0.023 | +0.54 |
| multistep | ccd − ccd_no_contradiction | ece | +0.0120 | ±0.0679 | 0.74 | 0.74 | +0.08 |
| multistep | ccd − ccd_no_revision | ece | +0.0943 | ±0.0548 | 0.0001 | 0.0001 | +0.75 |
| multistep | ccd − ccd_no_recurrence | ece | +0.0685 | ±0.0544 | 0.018 | 0.018 | +0.55 |
| multistep | ccd − ccd_random_phase | ece | +0.0331 | ±0.0584 | 0.28 | 0.28 | +0.25 |
| multistep | ccd − ccd_shuffled_provenance | ece | -0.0005 | ±0.0478 | 0.99 | 0.99 | -0.00 |
| multistep | ccd − hybrid_ns_matched | f1 | +0.3136 | ±0.0856 | 0.0001 | 0.0001 | +1.61 |
| multistep | ccd − real_rnn_matched | f1 | +0.2523 | ±0.1091 | 0.0008 | 0.0008 | +1.01 |
| multistep | ccd − real_gru_matched | f1 | +0.3039 | ±0.1064 | 0.0005 | 0.0005 | +1.25 |
| multistep | ccd − ccd_no_phase | f1 | +0.0241 | ±0.0134 | 0.0021 | 0.0021 | +0.79 |
| multistep | ccd − ccd_no_magnitude | f1 | -0.0076 | ±0.0063 | 0.029 | 0.029 | -0.52 |
| multistep | ccd − ccd_no_belief | f1 | +0.1920 | ±0.1136 | 0.0054 | 0.0054 | +0.74 |
| multistep | ccd − ccd_no_contradiction | f1 | +0.0159 | ±0.0202 | 0.13 | 0.13 | +0.35 |
| multistep | ccd − ccd_no_revision | f1 | -0.0076 | ±0.0063 | 0.029 | 0.029 | -0.52 |
| multistep | ccd − ccd_no_recurrence | f1 | -0.0049 | ±0.0068 | 0.18 | 0.18 | -0.32 |
| multistep | ccd − ccd_random_phase | f1 | +0.3464 | ±0.0139 | 0.0001 | 0.0001 | +10.90 |
| multistep | ccd − ccd_shuffled_provenance | f1 | +0.0173 | ±0.0195 | 0.087 | 0.087 | +0.39 |
| multistep | ccd − hybrid_ns_matched | nll | -0.3942 | ±0.1202 | 0.0001 | 0.0001 | -1.44 |
| multistep | ccd − real_rnn_matched | nll | -0.2639 | ±0.1608 | 0.0058 | 0.0058 | -0.72 |
| multistep | ccd − real_gru_matched | nll | -0.3301 | ±0.1580 | 0.0016 | 0.0016 | -0.92 |
| multistep | ccd − ccd_no_phase | nll | -0.2142 | ±0.0892 | 0.0008 | 0.0008 | -1.05 |
| multistep | ccd − ccd_no_magnitude | nll | +0.1234 | ±0.0758 | 0.0042 | 0.0042 | +0.71 |
| multistep | ccd − ccd_no_belief | nll | -0.1569 | ±0.1822 | 0.1 | 0.1 | -0.38 |
| multistep | ccd − ccd_no_contradiction | nll | -0.0104 | ±0.1045 | 0.85 | 0.85 | -0.04 |
| multistep | ccd − ccd_no_revision | nll | +0.1275 | ±0.0758 | 0.0001 | 0.0001 | +0.74 |
| multistep | ccd − ccd_no_recurrence | nll | +0.0980 | ±0.0756 | 0.018 | 0.018 | +0.57 |
| multistep | ccd − ccd_random_phase | nll | -0.6378 | ±0.0744 | 0.0001 | 0.0001 | -3.76 |
| multistep | ccd − ccd_shuffled_provenance | nll | -0.0299 | ±0.0698 | 0.41 | 0.41 | -0.19 |
| multistep | ccd − hybrid_ns_matched | precision | +0.3099 | ±0.0839 | 0.0001 | 0.0001 | +1.62 |
| multistep | ccd − real_rnn_matched | precision | +0.2623 | ±0.1122 | 0.0008 | 0.0008 | +1.02 |
| multistep | ccd − real_gru_matched | precision | +0.3049 | ±0.1063 | 0.0005 | 0.0005 | +1.26 |
| multistep | ccd − ccd_no_phase | precision | +0.0424 | ±0.0189 | 0.0006 | 0.0006 | +0.98 |
| multistep | ccd − ccd_no_magnitude | precision | -0.0116 | ±0.0094 | 0.029 | 0.029 | -0.54 |
| multistep | ccd − ccd_no_belief | precision | +0.1855 | ±0.1099 | 0.0054 | 0.0054 | +0.74 |
| multistep | ccd − ccd_no_contradiction | precision | +0.0097 | ±0.0244 | 0.68 | 0.68 | +0.17 |
| multistep | ccd − ccd_no_revision | precision | -0.0116 | ±0.0094 | 0.029 | 0.029 | -0.54 |
| multistep | ccd − ccd_no_recurrence | precision | -0.0071 | ±0.0098 | 0.18 | 0.18 | -0.32 |
| multistep | ccd − ccd_random_phase | precision | +0.4439 | ±0.0240 | 0.0001 | 0.0001 | +8.10 |
| multistep | ccd − ccd_shuffled_provenance | precision | +0.0175 | ±0.0182 | 0.07 | 0.07 | +0.42 |
| multistep | ccd − hybrid_ns_matched | recall | +0.3078 | ±0.0905 | 0.0001 | 0.0001 | +1.49 |
| multistep | ccd − real_rnn_matched | recall | +0.2353 | ±0.1055 | 0.0008 | 0.0008 | +0.98 |
| multistep | ccd − real_gru_matched | recall | +0.2935 | ±0.1082 | 0.0005 | 0.0005 | +1.19 |
| multistep | ccd − ccd_no_phase | recall | +0.0043 | ±0.0091 | 0.4 | 0.4 | +0.21 |
| multistep | ccd − ccd_no_magnitude | recall | -0.0034 | ±0.0041 | 0.25 | 0.25 | -0.37 |
| multistep | ccd − ccd_no_belief | recall | +0.1807 | ±0.1150 | 0.0054 | 0.0054 | +0.69 |
| multistep | ccd − ccd_no_contradiction | recall | +0.0210 | ±0.0221 | 0.091 | 0.091 | +0.41 |
| multistep | ccd − ccd_no_revision | recall | -0.0034 | ±0.0041 | 0.25 | 0.25 | -0.37 |
| multistep | ccd − ccd_no_recurrence | recall | -0.0025 | ±0.0045 | 0.37 | 0.37 | -0.25 |
| multistep | ccd − ccd_random_phase | recall | +0.1797 | ±0.0507 | 0.0001 | 0.0001 | +1.55 |
| multistep | ccd − ccd_shuffled_provenance | recall | +0.0165 | ±0.0240 | 0.35 | 0.35 | +0.30 |
| multistep | ccd − hybrid_ns_matched | unknown_vs_contradictory_accuracy | +0.3078 | ±0.0905 | 0.0001 | 0.0001 | +1.49 |
| multistep | ccd − real_rnn_matched | unknown_vs_contradictory_accuracy | +0.2353 | ±0.1055 | 0.0008 | 0.0008 | +0.98 |
| multistep | ccd − real_gru_matched | unknown_vs_contradictory_accuracy | +0.2935 | ±0.1082 | 0.0005 | 0.0005 | +1.19 |
| multistep | ccd − ccd_no_phase | unknown_vs_contradictory_accuracy | +0.0043 | ±0.0091 | 0.4 | 0.4 | +0.21 |
| multistep | ccd − ccd_no_magnitude | unknown_vs_contradictory_accuracy | -0.0034 | ±0.0041 | 0.25 | 0.25 | -0.37 |
| multistep | ccd − ccd_no_belief | unknown_vs_contradictory_accuracy | +0.1807 | ±0.1150 | 0.0054 | 0.0054 | +0.69 |
| multistep | ccd − ccd_no_contradiction | unknown_vs_contradictory_accuracy | +0.0210 | ±0.0221 | 0.091 | 0.091 | +0.41 |
| multistep | ccd − ccd_no_revision | unknown_vs_contradictory_accuracy | -0.0034 | ±0.0041 | 0.25 | 0.25 | -0.37 |
| multistep | ccd − ccd_no_recurrence | unknown_vs_contradictory_accuracy | -0.0025 | ±0.0045 | 0.37 | 0.37 | -0.25 |
| multistep | ccd − ccd_random_phase | unknown_vs_contradictory_accuracy | +0.1797 | ±0.0507 | 0.0001 | 0.0001 | +1.55 |
| multistep | ccd − ccd_shuffled_provenance | unknown_vs_contradictory_accuracy | +0.0165 | ±0.0240 | 0.35 | 0.35 | +0.30 |
| multistep | complex_belief_rnn − real_belief_rnn | accuracy | +0.1747 | ±0.0966 | 0.0074 | 0.0074 | +0.79 |
| multistep | complex_belief_rnn − real_belief_rnn | brier | -0.1993 | ±0.1097 | 0.0001 | 0.0001 | -0.80 |
| multistep | complex_belief_rnn − real_belief_rnn | ece | -0.0189 | ±0.0086 | 0.0001 | 0.0001 | -0.96 |
| multistep | complex_belief_rnn − real_belief_rnn | f1 | +0.1707 | ±0.0948 | 0.0074 | 0.0074 | +0.79 |
| multistep | complex_belief_rnn − real_belief_rnn | nll | -0.2839 | ±0.1537 | 0.0001 | 0.0001 | -0.81 |
| multistep | complex_belief_rnn − real_belief_rnn | precision | +0.1748 | ±0.0970 | 0.0074 | 0.0074 | +0.79 |
| multistep | complex_belief_rnn − real_belief_rnn | recall | +0.1638 | ±0.0924 | 0.0074 | 0.0074 | +0.78 |
| multistep | complex_belief_rnn − real_belief_rnn | unknown_vs_contradictory_accuracy | +0.1638 | ±0.0924 | 0.0074 | 0.0074 | +0.78 |
| multistep | complex_rnn − real_rnn_matched | accuracy | +0.2704 | ±0.1107 | 0.0008 | 0.0008 | +1.07 |
| multistep | complex_rnn − real_gru_matched | accuracy | +0.3149 | ±0.1047 | 0.0005 | 0.0005 | +1.32 |
| multistep | complex_rnn − real_rnn_matched | brier | -0.2781 | ±0.1132 | 0.0008 | 0.0008 | -1.08 |
| multistep | complex_rnn − real_gru_matched | brier | -0.3271 | ±0.1081 | 0.0005 | 0.0005 | -1.33 |
| multistep | complex_rnn − real_rnn_matched | ece | -0.0247 | ±0.0138 | 0.0014 | 0.0014 | -0.79 |
| multistep | complex_rnn − real_gru_matched | ece | -0.0284 | ±0.0131 | 0.0002 | 0.0002 | -0.95 |
| multistep | complex_rnn − real_rnn_matched | f1 | +0.2599 | ±0.1084 | 0.0008 | 0.0008 | +1.05 |
| multistep | complex_rnn − real_gru_matched | f1 | +0.3115 | ±0.1072 | 0.0005 | 0.0005 | +1.27 |
| multistep | complex_rnn − real_rnn_matched | nll | -0.3880 | ±0.1583 | 0.0007 | 0.0007 | -1.07 |
| multistep | complex_rnn − real_gru_matched | nll | -0.4542 | ±0.1497 | 0.0002 | 0.0002 | -1.33 |
| multistep | complex_rnn − real_rnn_matched | precision | +0.2739 | ±0.1126 | 0.0008 | 0.0008 | +1.07 |
| multistep | complex_rnn − real_gru_matched | precision | +0.3164 | ±0.1060 | 0.0005 | 0.0005 | +1.31 |
| multistep | complex_rnn − real_rnn_matched | recall | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| multistep | complex_rnn − real_gru_matched | recall | +0.2969 | ±0.1098 | 0.0005 | 0.0005 | +1.19 |
| multistep | complex_rnn − real_rnn_matched | unknown_vs_contradictory_accuracy | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| multistep | complex_rnn − real_gru_matched | unknown_vs_contradictory_accuracy | +0.2969 | ±0.1098 | 0.0005 | 0.0005 | +1.19 |
| multistep | complex_rnn_phase − real_gru_matched | accuracy | +0.3149 | ±0.1047 | 0.0005 | 0.0005 | +1.32 |
| multistep | complex_rnn_phase − real_rnn_matched | accuracy | +0.2704 | ±0.1107 | 0.0008 | 0.0008 | +1.07 |
| multistep | complex_rnn_phase − real_gru_matched | brier | -0.3274 | ±0.1081 | 0.0001 | 0.0001 | -1.33 |
| multistep | complex_rnn_phase − real_rnn_matched | brier | -0.2784 | ±0.1133 | 0.0005 | 0.0005 | -1.08 |
| multistep | complex_rnn_phase − real_gru_matched | ece | -0.0315 | ±0.0130 | 0.0001 | 0.0001 | -1.07 |
| multistep | complex_rnn_phase − real_rnn_matched | ece | -0.0279 | ±0.0141 | 0.0001 | 0.0001 | -0.87 |
| multistep | complex_rnn_phase − real_gru_matched | f1 | +0.3115 | ±0.1072 | 0.0005 | 0.0005 | +1.27 |
| multistep | complex_rnn_phase − real_rnn_matched | f1 | +0.2599 | ±0.1084 | 0.0008 | 0.0008 | +1.05 |
| multistep | complex_rnn_phase − real_gru_matched | nll | -0.4575 | ±0.1497 | 0.0001 | 0.0001 | -1.34 |
| multistep | complex_rnn_phase − real_rnn_matched | nll | -0.3913 | ±0.1586 | 0.0001 | 0.0001 | -1.08 |
| multistep | complex_rnn_phase − real_gru_matched | precision | +0.3164 | ±0.1060 | 0.0005 | 0.0005 | +1.31 |
| multistep | complex_rnn_phase − real_rnn_matched | precision | +0.2739 | ±0.1126 | 0.0008 | 0.0008 | +1.07 |
| multistep | complex_rnn_phase − real_gru_matched | recall | +0.2969 | ±0.1098 | 0.0005 | 0.0005 | +1.19 |
| multistep | complex_rnn_phase − real_rnn_matched | recall | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| multistep | complex_rnn_phase − real_gru_matched | unknown_vs_contradictory_accuracy | +0.2969 | ±0.1098 | 0.0005 | 0.0005 | +1.19 |
| multistep | complex_rnn_phase − real_rnn_matched | unknown_vs_contradictory_accuracy | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| multistep | hybrid_ns_matched − real_rnn_matched | accuracy | -0.0536 | ±0.1123 | 0.36 | 0.36 | -0.21 |
| multistep | hybrid_ns_matched − real_rnn_matched | brier | +0.0874 | ±0.1159 | 0.22 | 0.22 | +0.33 |
| multistep | hybrid_ns_matched − real_rnn_matched | ece | +0.0081 | ±0.0149 | 0.3 | 0.3 | +0.24 |
| multistep | hybrid_ns_matched − real_rnn_matched | f1 | -0.0613 | ±0.1096 | 0.27 | 0.27 | -0.25 |
| multistep | hybrid_ns_matched − real_rnn_matched | nll | +0.1304 | ±0.1613 | 0.21 | 0.21 | +0.35 |
| multistep | hybrid_ns_matched − real_rnn_matched | precision | -0.0476 | ±0.1107 | 0.41 | 0.41 | -0.19 |
| multistep | hybrid_ns_matched − real_rnn_matched | recall | -0.0725 | ±0.1072 | 0.21 | 0.21 | -0.30 |
| multistep | hybrid_ns_matched − real_rnn_matched | unknown_vs_contradictory_accuracy | -0.0725 | ±0.1072 | 0.21 | 0.21 | -0.30 |
| multistep | imag_complex − imag_real | accuracy | +0.2704 | ±0.1107 | 0.0008 | 0.0008 | +1.07 |
| multistep | imag_complex − imag_real | brier | -0.2784 | ±0.1133 | 0.0005 | 0.0005 | -1.08 |
| multistep | imag_complex − imag_real | ece | -0.0279 | ±0.0141 | 0.0001 | 0.0001 | -0.87 |
| multistep | imag_complex − imag_real | f1 | +0.2599 | ±0.1084 | 0.0008 | 0.0008 | +1.05 |
| multistep | imag_complex − imag_real | nll | -0.3913 | ±0.1586 | 0.0001 | 0.0001 | -1.08 |
| multistep | imag_complex − imag_real | precision | +0.2739 | ±0.1126 | 0.0008 | 0.0008 | +1.07 |
| multistep | imag_complex − imag_real | recall | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| multistep | imag_complex − imag_real | unknown_vs_contradictory_accuracy | +0.2387 | ±0.1042 | 0.0008 | 0.0008 | +1.00 |
| temporal | attn_phase − attn_real | conflict_resolution_accuracy | -0.0063 | ±0.0039 | 0.0081 | 0.92 | -0.70 |
| temporal | attn_phase − attn_real | f1 | -0.0096 | ±0.0348 | 0.6 | 1 | -0.12 |
| temporal | attn_phase − attn_real | final_accuracy | -0.0047 | ±0.0048 | 0.079 | 1 | -0.42 |
| temporal | attn_phase − attn_real | mean_adaptation_latency | +0.0002 | ±0.0174 | 0.94 | 1 | +0.01 |
| temporal | attn_phase − attn_real | pre_switch_accuracy | +0.0010 | ±0.0010 | 0.073 | 1 | +0.42 |
| temporal | attn_phase − attn_real | precision | -0.0507 | ±0.0580 | 0.1 | 1 | -0.38 |
| temporal | attn_phase − attn_real | recall | +0.0098 | ±0.0391 | 0.63 | 1 | +0.11 |
| temporal | attn_phase − attn_real | step_accuracy | +0.0000 | ±0.0012 | 1 | 1 | +0.00 |
| temporal | attn_phase − attn_real | unnecessary_change_rate | -0.0031 | ±0.0067 | 0.37 | 1 | -0.20 |
| temporal | ccd − hybrid_ns_matched | conflict_resolution_accuracy | -0.0013 | ±0.0085 | 0.77 | 1 | -0.07 |
| temporal | ccd − real_rnn_matched | conflict_resolution_accuracy | +0.0024 | ±0.0072 | 0.51 | 1 | +0.15 |
| temporal | ccd − real_gru_matched | conflict_resolution_accuracy | -0.0046 | ±0.0074 | 0.23 | 1 | -0.27 |
| temporal | ccd − ccd_no_phase | conflict_resolution_accuracy | +0.0088 | ±0.0038 | 0.0011 | 0.14 | +1.01 |
| temporal | ccd − ccd_no_magnitude | conflict_resolution_accuracy | -0.0011 | ±0.0060 | 0.71 | 1 | -0.08 |
| temporal | ccd − ccd_no_belief | conflict_resolution_accuracy | +0.0018 | ±0.0065 | 0.61 | 1 | +0.12 |
| temporal | ccd − ccd_no_contradiction | conflict_resolution_accuracy | +0.0005 | ±0.0052 | 0.87 | 1 | +0.04 |
| temporal | ccd − ccd_no_revision | conflict_resolution_accuracy | +0.0054 | ±0.0061 | 0.1 | 1 | +0.38 |
| temporal | ccd − ccd_no_recurrence | conflict_resolution_accuracy | +0.1688 | ±0.0101 | 0.0001 | 0.018 | +7.30 |
| temporal | ccd − ccd_random_phase | conflict_resolution_accuracy | +0.1409 | ±0.0101 | 0.0001 | 0.018 | +6.09 |
| temporal | ccd − ccd_shuffled_provenance | conflict_resolution_accuracy | +0.0026 | ±0.0044 | 0.26 | 1 | +0.26 |
| temporal | ccd − hybrid_ns_matched | f1 | -0.2490 | ±0.0804 | 0.0001 | 0.018 | -1.36 |
| temporal | ccd − real_rnn_matched | f1 | -0.2680 | ±0.0746 | 0.0001 | 0.018 | -1.58 |
| temporal | ccd − real_gru_matched | f1 | -0.1468 | ±0.0689 | 0.0007 | 0.091 | -0.93 |
| temporal | ccd − ccd_no_phase | f1 | +0.1224 | ±0.0431 | 0.0002 | 0.029 | +1.24 |
| temporal | ccd − ccd_no_magnitude | f1 | +0.0343 | ±0.0382 | 0.087 | 1 | +0.39 |
| temporal | ccd − ccd_no_belief | f1 | -0.0239 | ±0.0344 | 0.19 | 1 | -0.30 |
| temporal | ccd − ccd_no_contradiction | f1 | -0.0024 | ±0.0324 | 0.88 | 1 | -0.03 |
| temporal | ccd − ccd_no_revision | f1 | +0.0071 | ±0.0439 | 0.76 | 1 | +0.07 |
| temporal | ccd − ccd_no_recurrence | f1 | +0.1193 | ±0.0422 | 0.0002 | 0.029 | +1.24 |
| temporal | ccd − ccd_random_phase | f1 | +0.1224 | ±0.0431 | 0.0002 | 0.029 | +1.24 |
| temporal | ccd − ccd_shuffled_provenance | f1 | +0.0122 | ±0.0462 | 0.62 | 1 | +0.12 |
| temporal | ccd − hybrid_ns_matched | final_accuracy | -0.0022 | ±0.0083 | 0.64 | 1 | -0.12 |
| temporal | ccd − real_rnn_matched | final_accuracy | +0.0002 | ±0.0067 | 0.91 | 1 | +0.01 |
| temporal | ccd − real_gru_matched | final_accuracy | -0.0051 | ±0.0070 | 0.18 | 1 | -0.32 |
| temporal | ccd − ccd_no_phase | final_accuracy | +0.0071 | ±0.0044 | 0.007 | 0.8 | +0.70 |
| temporal | ccd − ccd_no_magnitude | final_accuracy | -0.0013 | ±0.0056 | 0.73 | 1 | -0.10 |
| temporal | ccd − ccd_no_belief | final_accuracy | +0.0009 | ±0.0062 | 0.76 | 1 | +0.06 |
| temporal | ccd − ccd_no_contradiction | final_accuracy | +0.0007 | ±0.0055 | 0.77 | 1 | +0.05 |
| temporal | ccd − ccd_no_revision | final_accuracy | +0.0051 | ±0.0058 | 0.099 | 1 | +0.38 |
| temporal | ccd − ccd_no_recurrence | final_accuracy | +0.1598 | ±0.0094 | 0.0001 | 0.018 | +7.45 |
| temporal | ccd − ccd_random_phase | final_accuracy | +0.1302 | ±0.0086 | 0.0001 | 0.018 | +6.62 |
| temporal | ccd − ccd_shuffled_provenance | final_accuracy | +0.0016 | ±0.0048 | 0.5 | 1 | +0.14 |
| temporal | ccd − hybrid_ns_matched | mean_adaptation_latency | +0.0153 | ±0.0313 | 0.4 | 1 | +0.21 |
| temporal | ccd − real_rnn_matched | mean_adaptation_latency | -0.0076 | ±0.0239 | 0.55 | 1 | -0.14 |
| temporal | ccd − real_gru_matched | mean_adaptation_latency | +0.0144 | ±0.0233 | 0.25 | 1 | +0.27 |
| temporal | ccd − ccd_no_phase | mean_adaptation_latency | -0.0136 | ±0.0314 | 0.43 | 1 | -0.19 |
| temporal | ccd − ccd_no_magnitude | mean_adaptation_latency | -0.0189 | ±0.0260 | 0.18 | 1 | -0.32 |
| temporal | ccd − ccd_no_belief | mean_adaptation_latency | +0.0127 | ±0.0358 | 0.51 | 1 | +0.15 |
| temporal | ccd − ccd_no_contradiction | mean_adaptation_latency | +0.0033 | ±0.0233 | 0.77 | 1 | +0.06 |
| temporal | ccd − ccd_no_revision | mean_adaptation_latency | -0.0047 | ±0.0230 | 0.71 | 1 | -0.09 |
| temporal | ccd − ccd_no_recurrence | mean_adaptation_latency | -3.6347 | ±0.2537 | 0.0001 | 0.018 | -6.28 |
| temporal | ccd − ccd_random_phase | mean_adaptation_latency | -2.9411 | ±0.2024 | 0.0001 | 0.018 | -6.37 |
| temporal | ccd − ccd_shuffled_provenance | mean_adaptation_latency | -0.0080 | ±0.0247 | 0.55 | 1 | -0.14 |
| temporal | ccd − hybrid_ns_matched | pre_switch_accuracy | +0.0027 | ±0.0019 | 0.0087 | 0.98 | +0.61 |
| temporal | ccd − real_rnn_matched | pre_switch_accuracy | -0.0031 | ±0.0018 | 0.0038 | 0.45 | -0.77 |
| temporal | ccd − real_gru_matched | pre_switch_accuracy | -0.0038 | ±0.0014 | 0.0001 | 0.018 | -1.20 |
| temporal | ccd − ccd_no_phase | pre_switch_accuracy | +0.0013 | ±0.0017 | 0.13 | 1 | +0.35 |
| temporal | ccd − ccd_no_magnitude | pre_switch_accuracy | -0.0002 | ±0.0014 | 0.73 | 1 | -0.08 |
| temporal | ccd − ccd_no_belief | pre_switch_accuracy | +0.0007 | ±0.0019 | 0.49 | 1 | +0.16 |
| temporal | ccd − ccd_no_contradiction | pre_switch_accuracy | +0.0015 | ±0.0021 | 0.16 | 1 | +0.32 |
| temporal | ccd − ccd_no_revision | pre_switch_accuracy | -0.0019 | ±0.0015 | 0.026 | 1 | -0.55 |
| temporal | ccd − ccd_no_recurrence | pre_switch_accuracy | +0.0258 | ±0.0021 | 0.0001 | 0.018 | +5.33 |
| temporal | ccd − ccd_random_phase | pre_switch_accuracy | +0.0158 | ±0.0023 | 0.0001 | 0.018 | +2.97 |
| temporal | ccd − ccd_shuffled_provenance | pre_switch_accuracy | +0.0007 | ±0.0010 | 0.17 | 1 | +0.32 |
| temporal | ccd − hybrid_ns_matched | precision | -0.1300 | ±0.1708 | 0.15 | 1 | -0.33 |
| temporal | ccd − real_rnn_matched | precision | -0.0935 | ±0.1523 | 0.25 | 1 | -0.27 |
| temporal | ccd − real_gru_matched | precision | -0.1065 | ±0.1442 | 0.16 | 1 | -0.32 |
| temporal | ccd − ccd_no_phase | precision | +0.4103 | ±0.1374 | 0.0002 | 0.029 | +1.31 |
| temporal | ccd − ccd_no_magnitude | precision | -0.0198 | ±0.2256 | 0.87 | 1 | -0.04 |
| temporal | ccd − ccd_no_belief | precision | -0.1171 | ±0.1431 | 0.13 | 1 | -0.36 |
| temporal | ccd − ccd_no_contradiction | precision | +0.0045 | ±0.1225 | 0.94 | 1 | +0.02 |
| temporal | ccd − ccd_no_revision | precision | -0.0650 | ±0.1065 | 0.25 | 1 | -0.27 |
| temporal | ccd − ccd_no_recurrence | precision | +0.3526 | ±0.1292 | 0.0002 | 0.029 | +1.20 |
| temporal | ccd − ccd_random_phase | precision | +0.4103 | ±0.1374 | 0.0002 | 0.029 | +1.31 |
| temporal | ccd − ccd_shuffled_provenance | precision | -0.1441 | ±0.1992 | 0.18 | 1 | -0.32 |
| temporal | ccd − hybrid_ns_matched | recall | -0.2214 | ±0.0718 | 0.0001 | 0.018 | -1.35 |
| temporal | ccd − real_rnn_matched | recall | -0.2630 | ±0.0674 | 0.0001 | 0.018 | -1.71 |
| temporal | ccd − real_gru_matched | recall | -0.1257 | ±0.0623 | 0.0007 | 0.091 | -0.89 |
| temporal | ccd − ccd_no_phase | recall | +0.0787 | ±0.0300 | 0.0002 | 0.029 | +1.15 |
| temporal | ccd − ccd_no_magnitude | recall | +0.0244 | ±0.0236 | 0.054 | 1 | +0.45 |
| temporal | ccd − ccd_no_belief | recall | -0.0143 | ±0.0247 | 0.28 | 1 | -0.25 |
| temporal | ccd − ccd_no_contradiction | recall | -0.0009 | ±0.0226 | 0.93 | 1 | -0.02 |
| temporal | ccd − ccd_no_revision | recall | +0.0046 | ±0.0325 | 0.78 | 1 | +0.06 |
| temporal | ccd − ccd_no_recurrence | recall | +0.0770 | ±0.0294 | 0.0002 | 0.029 | +1.15 |
| temporal | ccd − ccd_random_phase | recall | +0.0787 | ±0.0300 | 0.0002 | 0.029 | +1.15 |
| temporal | ccd − ccd_shuffled_provenance | recall | +0.0063 | ±0.0320 | 0.71 | 1 | +0.09 |
| temporal | ccd − hybrid_ns_matched | step_accuracy | -0.0003 | ±0.0023 | 0.82 | 1 | -0.05 |
| temporal | ccd − real_rnn_matched | step_accuracy | -0.0037 | ±0.0018 | 0.0009 | 0.11 | -0.92 |
| temporal | ccd − real_gru_matched | step_accuracy | -0.0091 | ±0.0017 | 0.0001 | 0.018 | -2.35 |
| temporal | ccd − ccd_no_phase | step_accuracy | +0.0072 | ±0.0019 | 0.0001 | 0.018 | +1.68 |
| temporal | ccd − ccd_no_magnitude | step_accuracy | -0.0000 | ±0.0015 | 0.98 | 1 | -0.00 |
| temporal | ccd − ccd_no_belief | step_accuracy | +0.0002 | ±0.0014 | 0.76 | 1 | +0.07 |
| temporal | ccd − ccd_no_contradiction | step_accuracy | +0.0009 | ±0.0016 | 0.28 | 1 | +0.25 |
| temporal | ccd − ccd_no_revision | step_accuracy | +0.0007 | ±0.0013 | 0.33 | 1 | +0.23 |
| temporal | ccd − ccd_no_recurrence | step_accuracy | +0.1076 | ±0.0031 | 0.0001 | 0.018 | +14.99 |
| temporal | ccd − ccd_random_phase | step_accuracy | +0.0984 | ±0.0028 | 0.0001 | 0.018 | +15.45 |
| temporal | ccd − ccd_shuffled_provenance | step_accuracy | +0.0010 | ±0.0012 | 0.13 | 1 | +0.36 |
| temporal | ccd − hybrid_ns_matched | unnecessary_change_rate | -0.0088 | ±0.0085 | 0.057 | 1 | -0.45 |
| temporal | ccd − real_rnn_matched | unnecessary_change_rate | +0.0188 | ±0.0101 | 0.0025 | 0.3 | +0.82 |
| temporal | ccd − real_gru_matched | unnecessary_change_rate | +0.0569 | ±0.0090 | 0.0001 | 0.018 | +2.76 |
| temporal | ccd − ccd_no_phase | unnecessary_change_rate | -0.0182 | ±0.0116 | 0.0054 | 0.63 | -0.69 |
| temporal | ccd − ccd_no_magnitude | unnecessary_change_rate | +0.0035 | ±0.0103 | 0.51 | 1 | +0.15 |
| temporal | ccd − ccd_no_belief | unnecessary_change_rate | -0.0071 | ±0.0082 | 0.1 | 1 | -0.38 |
| temporal | ccd − ccd_no_contradiction | unnecessary_change_rate | -0.0078 | ±0.0090 | 0.099 | 1 | -0.38 |
| temporal | ccd − ccd_no_revision | unnecessary_change_rate | -0.0013 | ±0.0076 | 0.74 | 1 | -0.07 |
| temporal | ccd − ccd_no_recurrence | unnecessary_change_rate | -0.2133 | ±0.0101 | 0.0001 | 0.018 | -9.25 |
| temporal | ccd − ccd_random_phase | unnecessary_change_rate | -0.2134 | ±0.0121 | 0.0001 | 0.018 | -7.74 |
| temporal | ccd − ccd_shuffled_provenance | unnecessary_change_rate | -0.0067 | ±0.0065 | 0.062 | 1 | -0.45 |
| temporal | complex_belief_rnn − real_belief_rnn | conflict_resolution_accuracy | +0.0016 | ±0.0039 | 0.41 | 1 | +0.18 |
| temporal | complex_belief_rnn − real_belief_rnn | f1 | -0.1285 | ±0.0749 | 0.0043 | 0.51 | -0.75 |
| temporal | complex_belief_rnn − real_belief_rnn | final_accuracy | +0.0016 | ±0.0041 | 0.52 | 1 | +0.17 |
| temporal | complex_belief_rnn − real_belief_rnn | mean_adaptation_latency | +0.0064 | ±0.0209 | 0.55 | 1 | +0.14 |
| temporal | complex_belief_rnn − real_belief_rnn | pre_switch_accuracy | +0.0002 | ±0.0014 | 0.78 | 1 | +0.06 |
| temporal | complex_belief_rnn − real_belief_rnn | precision | +0.0056 | ±0.1398 | 0.94 | 1 | +0.02 |
| temporal | complex_belief_rnn − real_belief_rnn | recall | -0.1136 | ±0.0606 | 0.002 | 0.24 | -0.82 |
| temporal | complex_belief_rnn − real_belief_rnn | step_accuracy | -0.0009 | ±0.0015 | 0.22 | 1 | -0.28 |
| temporal | complex_belief_rnn − real_belief_rnn | unnecessary_change_rate | +0.0007 | ±0.0069 | 0.84 | 1 | +0.05 |
| temporal | complex_rnn − real_rnn_matched | conflict_resolution_accuracy | -0.0330 | ±0.0098 | 0.0002 | 0.029 | -1.47 |
| temporal | complex_rnn − real_gru_matched | conflict_resolution_accuracy | -0.0400 | ±0.0104 | 0.0002 | 0.029 | -1.69 |
| temporal | complex_rnn − real_rnn_matched | f1 | -0.1063 | ±0.0776 | 0.015 | 1 | -0.60 |
| temporal | complex_rnn − real_gru_matched | f1 | +0.0149 | ±0.0903 | 0.75 | 1 | +0.07 |
| temporal | complex_rnn − real_rnn_matched | final_accuracy | -0.0316 | ±0.0090 | 0.0002 | 0.029 | -1.54 |
| temporal | complex_rnn − real_gru_matched | final_accuracy | -0.0369 | ±0.0099 | 0.0002 | 0.029 | -1.63 |
| temporal | complex_rnn − real_rnn_matched | mean_adaptation_latency | +0.0238 | ±0.0407 | 0.29 | 1 | +0.26 |
| temporal | complex_rnn − real_gru_matched | mean_adaptation_latency | +0.0458 | ±0.0442 | 0.045 | 1 | +0.45 |
| temporal | complex_rnn − real_rnn_matched | pre_switch_accuracy | -0.0072 | ±0.0018 | 0.0001 | 0.018 | -1.71 |
| temporal | complex_rnn − real_gru_matched | pre_switch_accuracy | -0.0080 | ±0.0020 | 0.0001 | 0.018 | -1.77 |
| temporal | complex_rnn − real_rnn_matched | precision | -0.0987 | ±0.0731 | 0.0093 | 1 | -0.59 |
| temporal | complex_rnn − real_gru_matched | precision | -0.1118 | ±0.1120 | 0.062 | 1 | -0.44 |
| temporal | complex_rnn − real_rnn_matched | recall | -0.0935 | ±0.0858 | 0.049 | 1 | -0.48 |
| temporal | complex_rnn − real_gru_matched | recall | +0.0438 | ±0.0908 | 0.35 | 1 | +0.21 |
| temporal | complex_rnn − real_rnn_matched | step_accuracy | -0.0235 | ±0.0028 | 0.0001 | 0.018 | -3.70 |
| temporal | complex_rnn − real_gru_matched | step_accuracy | -0.0289 | ±0.0034 | 0.0001 | 0.018 | -3.78 |
| temporal | complex_rnn − real_rnn_matched | unnecessary_change_rate | +0.1085 | ±0.0113 | 0.0001 | 0.018 | +4.21 |
| temporal | complex_rnn − real_gru_matched | unnecessary_change_rate | +0.1465 | ±0.0122 | 0.0001 | 0.018 | +5.25 |
| temporal | complex_rnn_phase − real_gru_matched | conflict_resolution_accuracy | -0.0102 | ±0.0047 | 0.0007 | 0.091 | -0.95 |
| temporal | complex_rnn_phase − real_rnn_matched | conflict_resolution_accuracy | -0.0032 | ±0.0048 | 0.22 | 1 | -0.29 |
| temporal | complex_rnn_phase − real_gru_matched | f1 | -0.0931 | ±0.0586 | 0.0066 | 0.77 | -0.70 |
| temporal | complex_rnn_phase − real_rnn_matched | f1 | -0.2143 | ±0.0698 | 0.0001 | 0.018 | -1.34 |
| temporal | complex_rnn_phase − real_gru_matched | final_accuracy | -0.0104 | ±0.0043 | 0.0003 | 0.04 | -1.06 |
| temporal | complex_rnn_phase − real_rnn_matched | final_accuracy | -0.0051 | ±0.0046 | 0.044 | 1 | -0.49 |
| temporal | complex_rnn_phase − real_gru_matched | mean_adaptation_latency | +0.0338 | ±0.0252 | 0.018 | 1 | +0.59 |
| temporal | complex_rnn_phase − real_rnn_matched | mean_adaptation_latency | +0.0118 | ±0.0244 | 0.36 | 1 | +0.21 |
| temporal | complex_rnn_phase − real_gru_matched | pre_switch_accuracy | -0.0017 | ±0.0012 | 0.016 | 1 | -0.59 |
| temporal | complex_rnn_phase − real_rnn_matched | pre_switch_accuracy | -0.0009 | ±0.0014 | 0.2 | 1 | -0.30 |
| temporal | complex_rnn_phase − real_gru_matched | precision | -0.0242 | ±0.1195 | 0.7 | 1 | -0.09 |
| temporal | complex_rnn_phase − real_rnn_matched | precision | -0.0112 | ±0.0966 | 0.82 | 1 | -0.05 |
| temporal | complex_rnn_phase − real_gru_matched | recall | -0.0854 | ±0.0507 | 0.0032 | 0.38 | -0.74 |
| temporal | complex_rnn_phase − real_rnn_matched | recall | -0.2227 | ±0.0611 | 0.0001 | 0.018 | -1.60 |
| temporal | complex_rnn_phase − real_gru_matched | step_accuracy | -0.0091 | ±0.0013 | 0.0001 | 0.018 | -3.17 |
| temporal | complex_rnn_phase − real_rnn_matched | step_accuracy | -0.0038 | ±0.0015 | 0.0003 | 0.04 | -1.14 |
| temporal | complex_rnn_phase − real_gru_matched | unnecessary_change_rate | +0.0561 | ±0.0071 | 0.0001 | 0.018 | +3.48 |
| temporal | complex_rnn_phase − real_rnn_matched | unnecessary_change_rate | +0.0181 | ±0.0088 | 0.0007 | 0.091 | +0.90 |
| temporal | hybrid_ns_matched − real_rnn_matched | conflict_resolution_accuracy | +0.0037 | ±0.0068 | 0.29 | 1 | +0.24 |
| temporal | hybrid_ns_matched − real_rnn_matched | f1 | -0.0191 | ±0.0365 | 0.33 | 1 | -0.23 |
| temporal | hybrid_ns_matched − real_rnn_matched | final_accuracy | +0.0024 | ±0.0063 | 0.45 | 1 | +0.17 |
| temporal | hybrid_ns_matched − real_rnn_matched | mean_adaptation_latency | -0.0229 | ±0.0259 | 0.1 | 1 | -0.39 |
| temporal | hybrid_ns_matched − real_rnn_matched | pre_switch_accuracy | -0.0057 | ±0.0020 | 0.0001 | 0.018 | -1.28 |
| temporal | hybrid_ns_matched − real_rnn_matched | precision | +0.0365 | ±0.0591 | 0.23 | 1 | +0.27 |
| temporal | hybrid_ns_matched − real_rnn_matched | recall | -0.0417 | ±0.0470 | 0.099 | 1 | -0.39 |
| temporal | hybrid_ns_matched − real_rnn_matched | step_accuracy | -0.0034 | ±0.0018 | 0.0007 | 0.091 | -0.84 |
| temporal | hybrid_ns_matched − real_rnn_matched | unnecessary_change_rate | +0.0276 | ±0.0076 | 0.0001 | 0.018 | +1.60 |
| temporal | imag_complex − imag_real | conflict_resolution_accuracy | -0.0032 | ±0.0048 | 0.22 | 1 | -0.29 |
| temporal | imag_complex − imag_real | f1 | -0.2143 | ±0.0698 | 0.0001 | 0.018 | -1.34 |
| temporal | imag_complex − imag_real | final_accuracy | -0.0051 | ±0.0046 | 0.044 | 1 | -0.49 |
| temporal | imag_complex − imag_real | mean_adaptation_latency | +0.0118 | ±0.0244 | 0.36 | 1 | +0.21 |
| temporal | imag_complex − imag_real | pre_switch_accuracy | -0.0009 | ±0.0014 | 0.2 | 1 | -0.30 |
| temporal | imag_complex − imag_real | precision | -0.0112 | ±0.0966 | 0.82 | 1 | -0.05 |
| temporal | imag_complex − imag_real | recall | -0.2227 | ±0.0611 | 0.0001 | 0.018 | -1.60 |
| temporal | imag_complex − imag_real | step_accuracy | -0.0038 | ±0.0015 | 0.0003 | 0.04 | -1.14 |
| temporal | imag_complex − imag_real | unnecessary_change_rate | +0.0181 | ±0.0088 | 0.0007 | 0.091 | +0.90 |