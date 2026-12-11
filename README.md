# Wave–Structure Interaction Animations

Animations of water-wave phenomena computed from the theory and programs in the books by
Jaw-Fang Lee (李兆芳). Each animation is made by the Python script in its folder, so it can be
reproduced and changed.

本儲存庫收錄李兆芳著作中水波與結構物互制現象的動畫。每支動畫由所在資料夾內的 Python 程式產生，
讀者可以自行重新產生或修改參數。

## Animations ／ 動畫

| No. | Animation 動畫 | Book and section 書中章節 | YouTube | Files 檔案 |
|---|---|---|---|---|
| 01 | Water-particle orbits under a progressive wave (linear theory)<br>進行波作用下水粒子的運動軌跡（線性理論） | Book 1, Chapters 2 and 3 (Video Links 2.1 and 3.2, Web Link 3.3)<br>第一本第 2、3 章 | [English](https://youtu.be/OPRTm7fWfbs)<br>[中文](https://youtu.be/3F3lEQLzTSA) | [01_progressive_wave_particle_orbits](01_progressive_wave_particle_orbits) |
| 02 | Ideal (potential) flow past a circular cylinder, with surface pressure coefficient<br>理想流（勢流）通過圓形斷面與表面壓力係數 | Book 1, Chapter 2 (Video Link 2.2)<br>第一本第 2 章 | [English](https://youtu.be/sFSqz3nQs44)<br>[中文](https://youtu.be/HNIK401y_I4) | [02_ideal_flow_past_cylinder](02_ideal_flow_past_cylinder) |
| 03 | Irregular waves as a superposition of regular waves, and a short-crested random sea<br>不規則波浪：規則波的疊加與短峰不規則海面 | Book 1, Chapter 3 (Web Link 3.1, Fig. 3-1)<br>第一本第 3 章 | [English](https://youtu.be/mcrOMfqqdDU)<br>[中文](https://youtu.be/fj15sT_Rjrs) | [03_irregular_sea_superposition](03_irregular_sea_superposition) |
| 04 | Wave diffraction around a vertical circular cylinder (MacCamy–Fuchs theory)<br>垂直圓柱周圍的波浪繞射（MacCamy–Fuchs 理論） | Book 1, Chapter 7 (Video Link 7.1; Figs. 7-3, 7-4)<br>第一本第 7 章 | [English](https://youtu.be/iIHXN6dnf9Q)<br>[中文](https://youtu.be/AeJUdzkwGOE) | [04_cylinder_diffraction_maccamy_fuchs](04_cylinder_diffraction_maccamy_fuchs) |
| 05 | The Dirac delta function as the limit of unit-area functions (rectangular and Gaussian sequences, sifting property, unit step)<br>Delta 函數：面積為 1、寬度趨近零的函數數列（矩形與高斯數列、篩選性質、單位階梯函數） | Book 4, Chapter 2 (Eq. 2-64)<br>第四本第 2 章 | [English](https://youtu.be/7-cA_QqsjvE)<br>[中文](https://youtu.be/rrSdEs9_42k) | [05_delta_function_sequences](05_delta_function_sequences) |
| 06 | Oblique wave generation by segmented paddles in a basin: paddle width and spurious waves (time-domain solution)<br>平面水池分段造波板的斜向造波：造波板寬度與寄生波（時間領域解析解） | Book 1, Chapter 13 (Eq. 13-52; conditions of Fig. 13-4)<br>第一本第 13 章 | [English](https://youtu.be/PtPMaS-Yd1k)<br>[中文](https://youtu.be/YCDH0sNFzUU) | [06_snake_wavemaker_basin](06_snake_wavemaker_basin) |
| 07 | Time-domain wave generation in a flume: piston wavemaker (sudden and ramped start), bottom displacement (tsunami-like) and inflow (undular bore)<br>斷面水槽的時間領域造波：造波板起動、底床抬升（類海嘯）與入流湧潮 | Book 1, Chapter 12 (Eqs. 12-29, 12-44, 12-72, 12-73; Figs. 12-6, 12-12 to 12-14)<br>第一本第 12 章 | [English](https://youtu.be/GNhiliShJFo)<br>[中文](https://youtu.be/oyv8iIqgnWw) | [07_time_domain_flume](07_time_domain_flume) |
| 08 | Piston and flap wavemakers: progressive and evanescent waves, water-particle velocities<br>直推式與直擺式造波板：進行波、振盪波與水粒子速度 | Book 1, Chapter 5 (Eqs. 5-85 to 5-95, 5-113; Problem 1)<br>第一本第 5 章 | [English](https://youtu.be/c1HkWhoRWtw)<br>[中文](https://youtu.be/tH2z41SiHNw) | [08_wavemaker_evanescent](08_wavemaker_evanescent) |
| 09 | Standing wave at a vertical wall, and reflection and transmission of waves at a step<br>直立壁前的駐波與波浪通過台階的反射與透射 | Book 1, Chapter 6 (Eqs. 6-15, 6-23 to 6-47; Fig. 6-9)<br>第一本第 6 章 | [English](https://youtu.be/7mcDTGnAg80)<br>[中文](https://youtu.be/05Bvc6PbFAQ) | [09_reflection_step](09_reflection_step) |
| 10 | Wave radiation by an oscillating rectangular structure: surge and roll of a submerged body, heave of a surface-piercing body<br>結構物運動造波：水中結構物水平運動與轉動、水面結構物垂直運動 | Book 1, Chapter 8 (Video Link 8.1; Sections 8.1 to 8.3; Figs. 8-2, 8-6, 8-8)<br>第一本第 8 章 | [English](https://youtu.be/31u-vjvrOpw)<br>[中文](https://youtu.be/OBWL6WwD3ZE) | [10_radiation_modes](10_radiation_modes) |

Each folder holds the English video (`.mp4`), the Chinese video (`_zh.mp4`), a still frame of each
(`.png`) and the script (`.py`). The videos are 1920 × 1080, 30 frames per second.

每個資料夾內有英文版影片（`.mp4`）、中文版影片（`_zh.mp4`）、各一張靜態畫面（`.png`）與產生程式（`.py`）。
影片為 1920 × 1080，每秒 30 格。

## Running the scripts ／ 執行程式

Python 3 with NumPy and Matplotlib, and `ffmpeg` on the PATH:

```
python progressive_wave_particle_orbits.py            # English
python progressive_wave_particle_orbits.py --lang zh  # 中文（需要 Noto Sans CJK TC 或 Microsoft JhengHei 字型）
```

## Books ／ 書籍

1. Lee, J.-F. (2026). *Fundamental Wave Theory for Ocean Structures: Wavemaker Theory, Scattering,
   Radiation, and Wave–Structure Interaction*. ISBN 979-8-14360-317-2.
2. Lee, J.-F. (2026). *The Boundary Element Method — An Introduction with Applications to Water Waves*.
   ISBN 979-8-14398-646-6.
3. Lee, J.-F. (2026). *Boundary Element Simulation of Nonlinear Wave Generation and Moored Floating
   Structures*. ISBN 979-8-14741-944-1.
   Programs: https://github.com/Jaw-Fang/BEM-Numerical-Wave-Tank
4. 李兆芳。《有限元素法──原理、程式建立、海洋工程應用》。
   Programs: https://github.com/Jaw-Fang/FEM-Ocean-Engineering

## License ／ 授權

- Scripts (`.py`): MIT License, see [LICENSE](LICENSE).
- Videos and images (`.mp4`, `.png`): Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/ . They may be shared and adapted with credit to
  Jaw-Fang Lee and a link to this repository.

程式採 MIT 授權；影片與圖片採 CC BY 4.0，註明作者李兆芳並附本儲存庫網址即可分享與改作。

## Author ／ 作者

Jaw-Fang Lee (李兆芳), Research Professor, Tainan Hydraulics Laboratory, National Cheng Kung University.
jflee@mail.ncku.edu.tw
