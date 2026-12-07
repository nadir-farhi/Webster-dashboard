## The algorithm used in this dashboard

**Junction.** Four arms (East, West, North, South), right-hand traffic, two stages:
* stage 1: movements coming from East and West, with their turns;
* stage 2: movements coming from North and South, with their turns.

The cycle is: real green of stage 1, yellow 1, integral red 1, real green of stage 2, yellow 2, integral red 2.

### Step 1 · Movements

A movement $e$ is a group of turning flows that use the same lanes (a lane group).
* Without a dedicated left-turn lane, the left, straight and right flows of an approach share the entering lanes and form one movement.
* With a dedicated left-turn lane, the approach has two movements: the left turn (1 lane), and straight + right (the other entering lanes).

### Step 2 · Loads and lost time

**Equivalent flow** of movement $e$, in pcu/h:

$$
Q_e \;=\; \sum_{d \,\in\, e}\; \sum_{t} \; q_{d,t}\; k_t \; k_d
$$

where $q_{d,t}$ is the measured flow of direction $d$ and vehicle type $t$, with the vehicle coefficients
$k_{\text{car}} = 1,\; k_{\text{heavy}} = 2,\; k_{\text{bus}} = 2,\; k_{\text{bicycle}} = 0.3$
and the turning coefficients $k_{\text{straight}} = 1,\; k_{\text{right}} = 1.1,\; k_{\text{left}} = 1.7$.

**Saturation flow** of movement $e$, by its number of lanes $n_e$ (multiplied by 0.9 in bad weather):

$$
S_e = \begin{cases} 1800 & n_e = 1 \\ 3200 & n_e = 2 \\ 4800 & n_e = 3 \end{cases} \quad \text{pcu/h}
$$

**Loads:**

$$
y_e = \frac{Q_e}{S_e}, \qquad Y_s = \max_{e \,\in\, s} \, y_e, \qquad Y = Y_1 + Y_2 .
$$

**Lost times.** For stage $s$, $TP_s$ is the time lost at the start of the real green (2 s) plus the time lost at the end of the yellow (2 s). The yellow is $J_s = 3$ s and the integral red $r_s = 2$ s by default.

$$
T = TP_1 + TP_2 + r_1 + r_2 .
$$

### Step 3 · Saturation test and cycle

If $Y \ge 1$, the junction is saturated: **stop**. Otherwise

$$
C_0 = \frac{1.5\,T + 5}{1 - Y}, \qquad C = \min\big(\max(C_0,\, C_{\min}),\, C_{\max}\big), \qquad [C_{\min}, C_{\max}] = [40, 90]\ \text{s}.
$$

### Step 4 · Green times

$$
V' = C - T, \qquad V'_s = V' \, \frac{Y_s}{Y}, \qquad V_s = V'_s + TP_s - J_s ,
$$

where $V'$ is the available useful green, $V'_s$ the useful green and $V_s$ the real green of stage $s$.
The effective green is $V_s + J_s$, and the red shown to the vehicles of stage $s$ is

$$
R_s = C - V_s - J_s .
$$

### Step 5 · Traffic-light diagram

Built from $V_s$, $J_s$ and $r_s$; stage 1 starts at $t = 0$.

### Step 6 · Pedestrians

Pedestrians crossing arm $e$ cross the whole road (entering lanes + left-turn lane + exit lanes, 3 m per lane), of width $L_e$. They need

$$
\theta_e = \max\!\left(\theta_{\min},\ \frac{L_e}{v}\right), \qquad \theta_{\min} = 6\ \text{s}, \quad v = 1\ \text{m/s by default.}
$$

People crossing the East or West arm walk while stage 1 is red, so $\theta_1 = \max(\theta_E, \theta_W)$; likewise $\theta_2 = \max(\theta_N, \theta_S)$.

* If $R_s \ge \theta_s$ for both stages, the plan is safe: **stop**.
* Otherwise, take a stage $e_1$ with $R_{e_1} < \theta_{e_1}$, set $R^*_{e_1} = \theta_{e_1}$, and let $e_2$ be the other stage. Then

$$
V'^{*}_{e_2} = R^*_{e_1} - (r_1 + r_2) - TP_{e_2}, \qquad V'^{*}_{e_1} = \frac{V'^{*}_{e_2}}{V'_{e_2}} \, V'_{e_1},
$$

  which keeps the proportion of the useful greens. Check the other stage with the updated plan, and correct it in the same way if needed.
* New cycle and real greens:

$$
C^* = V'^{*}_1 + V'^{*}_2 + T, \qquad V^*_s = V'^{*}_s + TP_s - J_s .
$$

**If $C^* > C_{\max}$.** For any plan,

$$
R_1 + R_2 = C + r_1 + r_2 ,
$$

so both pedestrian constraints can hold only if $C \ge \theta_1 + \theta_2 - (r_1 + r_2)$.
* If $C_{\max}$ is large enough, the cycle is set to $C_{\max}$ and the useful greens are re-split. Each stage gets at least

$$
V'_s \;\ge\; \theta_o - (r_1 + r_2) - TP_s ,
$$

  where $o$ is the other stage. Start from the Webster split at $C_{\max}$, raise a stage below its minimum to that minimum, and give the remaining time to the other stage.
* Otherwise $C^*$ is kept and a message says why.

### Capacity and saturation indicators

$$
\text{Cap}_e = S_e \, \frac{V'_s}{C}, \qquad \text{Sat}_e = \frac{Q_e}{\text{Cap}_e}, \qquad \text{Sat} = Y \, \frac{C}{C - T},
$$

where $V'_s$ is the useful green of the stage $s$ of movement $e$.

### Extra indicator

The Charts tab also shows Webster's mean delay against the cycle length, with $\lambda = V'_s / C$, $x_e = Q_e / \text{Cap}_e$ and $q_e = Q_e / 3600$:

$$
d_e = \frac{C\,(1-\lambda)^2}{2\,(1-\lambda x_e)} + \frac{x_e^2}{2\, q_e\, (1 - x_e)} - 0.65 \left(\frac{C}{q_e^2}\right)^{1/3} x_e^{\,2 + 5\lambda} ,
$$

averaged over the movements, weighted by their flows.

### Simulation (HighwayEnv)

* The final plan is simulated with IDM vehicles on the junction of highway-env's `intersection-v0`, using one representative lane per movement.
* Right turns have priority over the other movements of their stage.
* Left turns are permitted: they wait for gaps in the opposing straight and right-turning traffic. A left-turner still waiting when red starts clears during the integral red.
* With a dedicated left-turn lane, left-turners queue in their own lane and do not block the other vehicles.
* Pedestrians have priority over turning vehicles: a vehicle turning into an arm waits inside the junction while pedestrians are on the exit-lane side of that arm's crosswalk (the exit lanes plus one lane of margin).
* The warm-up is rounded up to a whole number of cycles, so $t = 0$ in the results is the start of the stage 1 green.

### Pedestrian simulation

Pedestrians arrive at random (Poisson) at both kerbs of each crosswalk. On arm $e$ of stage $s$, the pedestrian signal shows "walk" from the start of the red $R_s$ for

$$
G_e = \max\!\left(0,\; R_s - \frac{L_e}{v}\right),
$$

so that anyone who starts during "walk" has left the road before the vehicles get green. Pedestrians arriving outside "walk" wait, and all start at the start of the next red. For random arrivals, the expected mean wait is

$$
\bar w_e = \frac{(C - G_e)^2}{2\,C} .
$$
