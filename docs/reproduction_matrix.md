> **SUPERSEDED (2026-12-02).** This matrix maps the 2026-11-12 draft (paper_20261112_r3.pdf, 16 pages, 21 tables, 5 figures). Table numbers and batches no longer match the manuscript. Use REPRODUCE.md at the repository root instead.

# 澶嶇幇鐭╅樀锛氳鏂囨瘡寮犺〃 / 姣忓紶鍥惧搴旂殑浜х墿涓庨噸绠楀懡浠?
瀵圭収 `docs/paper_20261112_r3.pdf`锛?6 椤碉紝鍏?21 寮犺〃銆? 寮犲浘锛夈€傝〃鍙峰彇鑷?PDF 瀹為檯娓叉煋椤哄簭锛?涓?tex 閲岀殑 `\label` 涓€涓€瀵瑰簲锛堟嫭鍙峰唴鏄?label锛夈€?
鍑℃槸鏍?**鍙噸绠?* 鐨勮锛岄兘鑳藉彧鐢ㄦ湰浠撳簱锛堜唬鐮?+ `results/` + Release v1.0 鐨勫洓涓暟鎹垝鍒嗕笌
鍗佷竴涓喕缁撴鏌ョ偣锛夐噸璺戝嚭鏉ワ紝鍛戒护鍐欏湪绗洓鍒椼€傛爣 **澶栭儴** 鐨勮鏉ヨ嚜宸插彂琛ㄨ鏂囷紝鏈粨搴撲笉閲嶇畻銆?
`python scripts/verify_numbers.py` 浼氳嚜鍔ㄦ牳楠屽叾涓?126 涓暟瀛楋紙`126 pass, 0 fail` 鎵嶇畻閫氳繃锛夈€?
## 閫愯〃鐭╅樀

| 璁烘枃琛?| label | 鍐呭 | 浜х墿 | 閲嶇畻 / 鐘舵€?|
|---|---|---|---|---|
| 琛?1 | `tab:notation` | 涓昏绗﹀彿 | 鈥?| 瀹氫箟琛紝鏃犻渶鏁版嵁 |
| 琛?2 | `tab:forms` | 涓ょ娉ㄥ叆褰㈠紡鐨勫彲姣旇竟鐣?| 鈥?| 瀹氫箟涓庡崗璁瘮杈冿紝闈炴€ц兘鏁板瓧 |
| 琛?3 | `tab:data` | D-clean 鍒掑垎鐨勪簨瀹炶妯?| `data/*/metadata_clean.json` | 鍙噸绠楋細`python repro.py check` |
| 琛?4 | `tab:finalconfig` | 鍏粍鍚?seed0 鍐荤粨閰嶇疆锛堝崟婧?/ 鑱斿悎 / VALID 鍗曟簮韬唤锛?| `results/local/clean/*_valid.json` 鐨?`picks` | 鍙噸绠楋細`emit_latex.py --report results/local/clean_report.json --outdir results/local/rows` |
| 琛?5 | `tab:public` | 鍏紑鍒掑垎瀹屾暣鏂囩尞瀵圭収锛?3 鍒楋級 | 鏂囩尞琛?*澶栭儴**锛圱eRDy Table 2锛夛紱鏈枃琛?= `results/local/c11/*_ranks.npz` 鐨?`fused` | 鏈枃琛屽彲閲嶇畻锛歚hk_table.py results/local/c11 --compact`锛涙枃鐚涓嶅彲閲嶇畻 |
| 琛?6 | `tab:full` | 鍏紑 GDELT seed0 鍏ㄩ噺 TEST 澶嶆牳 | `results/server_GDELTpub_full_s0_test{,_shuffled}.json`銆乣鈥leakstrat.json` | 鍙噸绠楋紙璇?JSON锛夛細`verify_numbers.py` B 缁?|
| 琛?7 | `tab:clean` | 鍏粍鍚?脳 浜旇噦涓昏〃锛坰eed0锛?| `results/local/clean_report.json` | 鍙噸绠楋細`clean_report.py --boot 5000 --seed 20261111` 鎴?`repro.py table` |
| 琛?8 | `tab:dcleanfull` | GDELT D-clean 鍏ㄩ噺銆佸喕缁撳缃戞牸閰嶇疆 | `results/local/clean_e2/GDELT_dclean_{TeRDy,TCE}_locked2{,_pure}.json` | 鍙噸绠楋細`emit_dclean.py --dir results/local/clean_e2 --outdir results/local/rows` |
| 琛?9 | `tab:seedgain` | 涓夌瀛愬鐩婃眹鎬伙紙18 涓瀛愯繍琛岋級 | `clean_report.json` 鐨?`rows`锛坄stage=main` 浼樺厛鍘婚噸锛?| 鍙噸绠楋細`emit_latex.py` 浜?`tab_seedgain.tex` |
| 琛?10 | `tab:seen` | seen/unseen 閰嶅澧炵泭 | `results/local/seen_legacy/*.json` | 鍙噸绠楋細`emit_seen.py --batch legacy` |
| 琛?11 | `tab:freq` | 鍘嗗彶棰戠巼鍥涘彉浣?| `results/local/freqbase/<ds>_<bb>_{valid,test}.json` | 鍙噸绠楋細`emit_freq.py` |
| 琛?12 | `tab:coverage` | CP 鏀寔搴﹀垎妗?| `results/local/buckets*/` + `buckets*_analysis.json` | **閮ㄥ垎涓嶄竴鑷?*锛岃鈥滃凡鐭ヤ笉涓€鑷粹€濈 1 鏉?|
| 琛?13 | `tab:agreement` | CP鈥揇R 涓€鑷存€т唬鐞嗗垎妗?| 鍚屼笂 | 鍚屼笂 |
| 琛?14 | `tab:alignedci` | seed0 浜嬪疄绾ч厤瀵瑰尯闂达紙6 琛?CI锛?| `clean_report.json` 鐨?`paired` | 鍙噸绠楋細`clean_report.py --boot 5000 --seed 20261111` |
| 琛?15 | `tab:rankchanges` | 鐩爣瀹炰綋鍚嶆鍙樺寲锛堟敼鍠?閫€鍖?涓嶅彉锛?| `clean_report.json` 鐨?`paired.*.improved/degraded/unchanged` | 鍙噸绠楋細`emit_latex.py` 浜?`tab_rankchanges.tex` |
| 琛?16 | `tab:seed` | TeRDy 鍏紑鍒掑垎閫愮瀛愰厤瀵?| `results/local/c11/*_ranks.npz`銆乣results/server_summary_*.json` | 鍙噸绠楋細`hk_table.py`銆乣verify_numbers.py` A 缁?|
| 琛?17 | `tab:gammawide` | 鎵╁睍 DR 寮哄害缃戞牸涓婃帰锛堝缃戞牸锛?| `results/local/clean_e2/GDELT_{TeRDy,TCompoundE}_valid.json` | 鍙噸绠楋細`emit_gamma_wide.py --e2 results/local/clean_e2` |
| 琛?18 | `tab:seedicews` | ICEWS 涓ら骞查€愮瀛愪簲鑷?| `results/local/clean/ICEWS*_s{0,1,2}_{valid,test}.json` | 鍙噸绠楋細`emit_latex.py` 浜?`tab_seedicews.tex` |
| 琛?19 | `tab:finalgrid` | 鍚勮噦鍊欓€夌綉鏍艰寖鍥?| `results/local/clean/*_valid.json` 鐨?`arms` | 鍙噸绠楋細`emit_finalgrid.py` |
| 琛?20 | `tab:seedarms` | GDELT 涓?seed 浜旇噦 | `results/local/clean_e2/GDELT_*_{valid,test}.json` | 鍙噸绠楋細`emit_latex.py` 浜?`tab_seedarms.tex` |
| 琛?21 | `tab:gamma`锛堥檮褰曪級 | **鏃ф壒娆?*鐨?DR 寮哄害鎵弿 | `results/server_GAMMA_ICEWS{14,05-15}_s0_test.json` | 鍘嗗彶瀵圭収锛屼笉鍙備笌閫夊弬锛涜 JSON 鍙牳瀵?|

## 閫愬浘鐭╅樀锛堝叡 4 寮犲浘锛?
| 璁烘枃鍥?| label | 鍐呭 | 浜х墿 | 閲嶇畻 |
|---|---|---|---|---|
| 鍥?1 | `fig:motivation` | 鍔ㄦ満绀烘剰锛堝巻鍙查噸澶?vs 鐩稿叧浜嬪疄锛?| `docs/assets/dsr_motivation_vector.pdf` | 鐭㈤噺绀烘剰鍥撅紝闈炴暟鎹浘 |
| 鍥?2 | `fig:tree` | 鏂规硶璺嚎鏍戯紙TeRDy / TeCES / TiRano / DSR锛?| 绋垮唴 TikZ 缁樺埗 | 婧愬湪 tex 閲岋紝缂栬瘧鍗抽噸寤?|
| 鍥?3 | `fig:flow` | DSR 涓绘祦绋嬶紙涓婃帓寤哄簱銆佷笅鎺掓煡璇級 | 绋垮唴 TikZ 缁樺埗 | 鍚屼笂 |
| 鍥?4 | `fig:compare` | 鍏粍鍚堝弻婧愬鐩婃潯褰㈠浘 | 绋垮唴 TikZ锛屽叚涓暟鍊兼潵鑷?`results/local/clean_report.json`锛汸NG 鐗堝湪 `figs/fig_gain_vs_backbone_dsr.png` | 鏁板€煎彲閲嶇畻锛坄clean_report.json` 鐨?`both - best_single`锛夛紱PNG 鐗堢敱 `scripts/fig_gain_vs_backbone_dsr.py` 鐢熸垚 |

闄勫綍 B.2 鐨?H@k 鍏ㄨ〃锛?0 琛?MRR / H@1 / H@3 / H@10锛夌敱 `hk_table.py results/local/c11 --compact`
鐢熸垚锛屼骇鐗?`results/local/hk_table.md`銆?
## 涓ゅ seen/unseen 鍙ｅ緞锛堜笉鍙贩鍐欙級

| 鎵规 | 姣旇緝瀵硅薄 | 浜х墿 | 鐢熸垚鍛戒护 |
|---|---|---|---|
| `legacy`锛堣鏂囪〃 10 鐢ㄧ殑锛?| 楠ㄥ共 鈫?DR 娈嬪樊锛?\lambda=0.2$锛?| `results/local/seen_legacy/*.json` | `decomp_ranks.py --split test --ranks results/ranks/resid*_test_ranks.npz` |
| `clean`锛堣ˉ鍏呮牳瀵癸級 | 鍚屾鏌ョ偣楠ㄥ共 鈫?DSR 涓夐€氶亾 | `results/local/seen/*.json` | `decomp_clean.py --arm both --baseline backbone` |

涓ゆ壒鐨勭粷瀵规暟鍊煎樊 0.001鈥?.02锛堜緥濡?ICEWS14/TeRDy seed0 鐨?unseen 骞冲潎澧炵泭
legacy `+0.0036`銆乧lean `+0.0044`锛夛紝鏂瑰悜涓€鑷翠絾**涓嶅彲浜掓崲寮曠敤**銆?
## 宸茬煡涓嶄竴鑷达紙濡傚疄璁板綍锛屾湭闅愯棌锛?
1. **琛?12 鐨?`ICEWS05-15 / TCompoundE` 涓€琛岃法鎵规娣风敤 鈥斺€?宸插湪 r4 淇帀銆?*
   r3 鍙婁箣鍓嶏細`no_history` 妗舵潵鑷?`buckets2`锛坄dr=both=0.3327`锛夛紝鑰?`few_1_9` 涓?   `many_10plus` 鏉ヨ嚜 `buckets3`锛坄0.6560/0.6633`銆乣0.6904/0.6996`锛夈€備笁涓壒娆℃槸涓嶅悓
   閫夊弬鎵规锛歚buckets`锛坄g1=0.1`锛屾棤 `g1_cp`锛夈€乣buckets2`锛坄g1_cp=0.02`锛夈€?   `buckets3`锛坄g1_cp=0.10`锛夈€?   **r4 澶勭疆**锛氱粺涓€鍒?`buckets3` 鈬?璇ヨ no_history锛堣〃 12锛? cp_empty锛堣〃 13锛夋敼涓?   `dr=both=0.3337`锛屽苟鍦?`tab:coverage` 鐨?caption 鍐欐槑銆屾瘡琛岀殑涓変釜妗跺彇鑷悓涓€閫夊弬鎵规銆嶃€?   鎹㈢畻鑴氭湰 `scripts/fix_bucket_batch.py`锛堜笁澶勬柇瑷€寮忔浛鎹級銆?   鑻ユ敼鐢?`buckets2` 缁熶竴锛屽垯 `few/many` 搴斾负 `0.6561/0.6634`銆乣0.6910/0.7001`銆?2. **琛?5 鐨?GDELT 澶嶇幇琛?`0.4659`** 鏄?TeRDy 瀹樻柟澶嶇幇璁板綍閲岀殑 seed0 鍊?   锛坄terdy_path/REPRO_RESULTS.md`锛屼笁 seed 0.4659/0.4661/0.4664锛夛紝涓嶆槸鏈粨搴?   `results/local/c11` 閲嶇畻鍑虹殑涓夌瀛愬潎鍊硷紙鍚庤€呬负 `0.4671`锛夈€備袱鑰呭彛寰勪笉鍚岋細
   鍓嶈€呮槸瀹樻柟 split 涓婇噸璁紝鍚庤€呮槸 DSR 妫€绱㈡壒娆＄殑楠ㄥ共銆傚紩鐢ㄦ椂椤绘敞鏄庢潵婧愩€?3. **琛?12 / 琛?13 鐨?GDELT 涓よ**鐢ㄧ殑鏄棫璇婃柇鎵规閫夊弬锛堝弻婧?0.4071 / 0.4069锛夛紝
   涓庝富琛ㄦ渶缁堝€硷紙0.4073 / 0.4075锛夊樊 鈮?.003锛涜〃娉ㄥ凡澹版槑锛屼笉鍙備笌涓昏〃姣旇緝銆?
## 涓€閿牳楠?
```bash
python scripts/verify_numbers.py
# 126 checks, 126 pass, 0 fail

python scripts/check_tables.py
# 14 table(s) match their emitters exactly, 0 mismatch, 0 skipped
```

`verify_numbers.py` 鎸?A鈥揌 鍏粍閫愭潯姣斿锛氫笁绉嶅瓙鍧囧€笺€佸叕寮€ GDELT 鍏ㄩ噺涓庢墦涔卞鐓с€丏-clean 鍏ㄩ噺銆?瀹界綉鏍?DR 宄板€笺€侀鐜囨秷铻嶃€乻een/unseen銆佽鐩栦笌涓€鑷存€у垎妗躲€佷富琛ㄤ笌閰嶅鍖洪棿涓庣瀛愯仛鍚堛€?浠讳竴鏉″涓嶄笂灏变互闈為浂鐮侀€€鍑猴紝骞舵墦鍗扳€滆鏂囧€?vs 閲嶇畻鍊尖€濄€?
`check_tables.py` 鍙栫浠堕噷 14 寮犺〃鐨?tabular 浣擄紝閫愯涓?`results/local/rows/` 鐨勭敓鎴愬櫒杈撳嚭姣斿
锛堝彧鎶樺彔绌虹櫧銆佷笉鍔ㄦ暟瀛楋級銆傚畠鐨勪綔鐢ㄦ槸闃叉鈥滆〃鏍艰鎵嬫敼杩囪€屼骇鐗╂病璺熶笂鈥濓紝杩欎篃鏄〃 12 璺ㄦ壒娆¤
鑳借鍙戠幇鐨勫師鍥犮€?