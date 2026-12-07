## Review of the algorithm in "Dashboard Traffic Signal Control by Webster Method"

The method is clear and, with the defaults, internally consistent: building the plan from the useful greens gives back exactly the cycle,
because Σ(V_s + J_s + r_s) = Σ(V'_s + TP_s + r_s) = V' + T = C. The points below are errors, ambiguities or missing values, with the choice made in the dashboard.

### Errors

1. **Pedestrian crossing time `theta = max(theta_min, v L)`.** A time is a distance divided by a speed, so it should be `max(theta_min, L / v)`. The two agree only when v = 1 m/s; with v = 0.8 m/s and L = 12 m, `v L` gives 9.6 s instead of 15 s.
   *Dashboard:* L / v by default. The literal `v x L` can be selected in the sidebar.
2. **Which red time is compared to theta.** The document defines a *useful red* `C − V'_s`, but its correction formula `V'*_e2 = R*_e1 − (r1 + r2) − TP_2` is only correct for the **red shown to vehicles**, `R_s = C − V_s − J_s`. For stage 1 this gives `R_1 = V'_2 + TP_2 + r1 + r2`, so setting `R_1 = theta_1` gives the document's formula. With the useful red, `R_1 = V'_2 + T`, and the formula would also need to subtract TP_1.
   *Dashboard:* the check and the correction use `R_s = C − V_s − J_s`. Both reds are shown in step 4.
3. **The capacity and the junction saturation use different greens.** `C_e = S_e V_e / C` uses the real green, but `Sat = Y C / (C − T)` is what you get with the useful green: for a critical movement, `Q/(S V'_s / C) = Y C / (C − T)`. With the defaults, `V_s = V'_s + 1 s`, so the movement saturations come out slightly lower than the junction's.
   *Dashboard:* the real green is used by default, as in the document. "Useful green" (classical Webster) can be selected in the sidebar.

### Ambiguities and missing values

4. **"Two entries and two exits."** The text then uses four approaches (E, W, N, S), each with turning movements. That is a four-arm junction with four entries and four exits.
5. **No default for the yellow time J.** *Dashboard:* 3 s per stage, editable.
6. **Saturation flow per lane is not constant.** The defaults are 1800 for 1 lane, 3200 for 2 lanes (1600 per lane) and 4800 for 3 lanes (1600 per lane). If 2 lanes was meant to be 3600, please confirm. *Dashboard:* the document's values, editable.
7. **Movement or approach.** The load is defined per "entering movement", but the saturation flow is given per approach and the lanes are shared. *Dashboard:* one movement per approach. Its flow `Q_e` is the sum of its left, straight and right flows in pcu (type coefficient × turning coefficient), and its saturation flow is the approach's `S_e`.
8. **Saturation test.** The test "Y > 1" leaves out Y = 1, where Webster's formula divides by zero. Also, once C is clipped to C_max, the junction is already over capacity when `Y > (C_max − T)/C_max` (0.867 with the defaults), because then `Sat = Y C/(C − T) > 1`. *Dashboard:* it stops at Y ≥ 1 and shows Sat, so this second case is visible.
9. **Road width L for pedestrians.** It is not said which lanes count: the entering lanes only, or the whole road with both directions. *Dashboard:* a "lanes crossed by pedestrians" value per arm (L = lanes × 3 m), which defaults to the whole road.
10. **Which stage a crossing belongs to.** Pedestrians crossing the East or West arm walk while stage 1 is red, so stage 1 has `theta_1 = max(theta_E, theta_W)`. Likewise `theta_2 = max(theta_N, theta_S)`. This should be written explicitly.
11. **Second pedestrian check.** "Then we check if R_e2 < theta_e2" must use the plan updated after the first correction. Both corrections scale the useful greens by the same ratio, and the ratio only grows, so one pass is enough. The whole correction is equivalent to multiplying both useful greens by `k = max(1, (theta_1 − r1 − r2 − TP_2)/V'_2, (theta_2 − r1 − r2 − TP_1)/V'_1)`.
12. **The corrected cycle C\* is not clipped, and clipping it with the same proportions does not work.** For any plan, `R_1 + R_2 = C + r1 + r2`. Both constraints can therefore hold only if `C ≥ θ_1 + θ_2 − (r1 + r2)`. The document's C\* is the smallest cycle that keeps the Webster proportions and satisfies both constraints, with one of them exactly tight. Scaling its greens down to C_max breaks that tight constraint every time. Capping is possible only with a different split: each stage gets at least the useful green its opposite red needs, `V'_s ≥ θ_o − (r1 + r2) − TP_s`, and only if `C_max ≥ θ_1 + θ_2 − (r1 + r2)`. Such a split can overload the other stage.
    *Dashboard:* a choice in the sidebar. "Keep C\*" (document, default) keeps the cycle above C_max. "Cap at C max" re-splits the greens when that is feasible, and otherwise keeps C\* with a message.
13. **Step 6 of the summary says "go to step 3".** The correction doesn't recompute Webster's cycle. It replaces steps 4 and 5, then the pedestrian check is done again. "Go to step 4 with the corrected useful greens" would be more precise.
14. **Minor wording.** "Los time" should be "lost time". "Yellow green time" should be "yellow time". In "r1 and +r2", the "+" is extra. The real green of stage s should be written `V_s = V'_s + TP_s − J_s` with `J_s` (the text says "J is the yellow time for stage s").

### Additions in the dashboard (not in the document)

* An optional chart of Webster's 3-term mean delay against the cycle length, to show where C₀ and C fall.
* The HighwayEnv simulation (see the Simulation tab), as asked in the document.
