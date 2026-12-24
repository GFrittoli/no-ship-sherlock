# The math behind the code

Each section explains one idea the code relies on, with the formula, the
intuition, and a worked example with real numbers from this project. The
matching code is in [`code-explained.md`](code-explained.md).

**This file is updated every time new code needs new math.**

---

## 1. What a radar pixel measures

Sentinel-1 sends a microwave pulse (wavelength 5.5 cm, "C-band") sideways
and down, and records the echo. Each pixel stores a **digital number (DN)**
proportional to the **amplitude** *A* of the echo.

- **Calm water** acts like a mirror. The pulse bounces *away* from the satellite, so the pixel is dark.
- **A ship** has a deck and a hull at right angles. Together with the sea surface they form a **corner reflector**: the wave bounces deck → hull → back to the satellite. That's a very strong echo, so the pixel is bright.
- **Wind** roughens the sea, so more energy comes back and the sea looks greyer. This is why one fixed threshold can't work everywhere (§7).

**Intensity** is amplitude squared, *I = A²*. It's proportional to the echo's power.

Note: our images store `20·log10(DN)` of the raw digital numbers, not calibrated σ0. The plots label the colour bar σ0 (dB) for readability; radiometric calibration (the annotation's calibration look-up table) is still to do and matters before comparing scenes, satellites or areas.

---

## 2. Decibels (dB)

Radar brightness spans a huge range. A ship can be 10,000× brighter than calm
sea. The logarithmic **decibel** scale compresses that:

$$\text{dB} = 10\log_{10}(I) = 10\log_{10}(A^2) = 20\log_{10}(A)$$

So `20 * log10(DN)` (amplitude) and `10 * log10(intensity)` give the same number.
To go back: $I = 10^{\text{dB}/10}$ (`db_to_linear`).

Useful rule: **+10 dB = 10× the power, +3 dB ≈ 2×.**
In our image, calm sea is ~35–41 dB and ships reach 60–70 dB, i.e. 10²–10³·⁵
(100 to 3,000) times brighter.

Why use dB for **looking** but intensity for **statistics**? Averages and
variances (§7) must be computed on the physical quantity (power). The mean of
the dB values is *not* the dB of the mean.

---

## 3. Speckle: why the sea looks grainy

Inside each 10 m pixel there are many small scatterers (wavelets). Their echoes
add up with random phases, sometimes reinforcing and sometimes cancelling.
The result is **speckle**: random grain, even over perfectly uniform sea.

Statistics: averaging *L* independent looks (Sentinel-1 GRD has *L* ≈ 4.4, the
"equivalent number of looks") makes intensity follow a **Gamma distribution**:

$$p(I) = \frac{L^L I^{L-1}}{\Gamma(L)\,\mu^L} e^{-L I/\mu}, \qquad \text{mean } = \mu,\quad \text{std } = \frac{\mu}{\sqrt{L}}$$

The key fact is that **the tail is much heavier than a Gaussian's.** Very bright
speckle pixels are rare but far from impossible. See §7 for why that mattered.

---

## 4. Linear interpolation (AIS position at image time)

A ship reports position $P_a$ at time $t_a$ and $P_b$ at $t_b$. The image was
taken at $t$, with $t_a \le t \le t_b$. Assuming straight, constant-speed
motion over a few seconds:

$$f = \frac{t - t_a}{t_b - t_a}, \qquad P(t) = P_a + f\,(P_b - P_a)$$

$f$ is the fraction of the way travelled: 0 at $a$, 1 at $b$.

**Example:** reports at 05:23:45 (lat 55.700) and 05:23:55 (lat 55.702), image
at 05:23:50, so $f = 5/10 = 0.5$ and lat = 55.700 + 0.5·0.002 = **55.701**.

Doing this with latitude/longitude directly is fine over seconds (metres), because the
Earth's curvature is negligible at that scale.

---

## 5. Otsu's threshold (sea vs land)

After smoothing, the image histogram has two humps: dark sea and bright land.
Otsu's method picks the cut value *t* that best separates them. It
**maximises the between-class variance**:

$$\sigma_B^2(t) = w_0(t)\,w_1(t)\,\big(m_0(t) - m_1(t)\big)^2$$

- $w_0, w_1$ = number of pixels below / above *t*
- $m_0, m_1$ = their average values

Intuition: we want both groups to be big *and* far apart. This is equivalent to
minimising the spread *inside* each group. The code computes $\sigma_B^2$ for all
256 possible cuts at once using running sums (`cumsum`).

---

## 6. Morphology (cleaning the mask)

The mask is a grid of True/False. With a small square "brush":

- **Erosion**: a pixel stays True only if *all* its neighbours are True. That shrinks regions by 1 px.
- **Dilation**: a pixel becomes True if *any* neighbour is True. That grows regions by 1 px.
- **Opening** = erosion, then dilation. Small specks vanish (they're eroded to nothing and can't grow back), while big regions keep their shape.
- **Closing** = dilation, then erosion. Small holes get filled.

`binary_erosion(..., iterations=50)` = 50 px × 10 m = **500 m coastal buffer**.

**Connected components** (`label`): a flood-fill gives each separate region its
own number. Counting pixels per region lets us drop lakes under 50 km²
(500,000 px × 100 m² per px).

---

## 7. CFAR: the detector

### The test
For each pixel with intensity $I$, we estimate the local sea from a **ring**
around it: the square of side 81 px (810 m) minus the inner square of side 31 px (310 m).
The inner "guard" area is excluded so the ship's own pixels don't inflate the
background. Detection if

$$I > \hat\mu + k\,\hat\sigma$$

### Mean and variance from sums
With $n$ ring pixels, $S_1 = \sum I$ and $S_2 = \sum I^2$:

$$\hat\mu = \frac{S_1}{n}, \qquad \hat\sigma^2 = \frac{S_2}{n} - \hat\mu^2$$

(variance = "mean of squares minus square of mean").

### Why it's fast
A ring sum = (sum over big square) − (sum over small square). A box sum can be
computed for **every** pixel with a moving average (`uniform_filter`), whose
cost doesn't depend on the window size. That's ~68 million pixels in ~6 s.

### Why "Constant False Alarm Rate"
The threshold adapts to the local $\hat\mu$, $\hat\sigma$. Calm or windy, the
*probability that a pure-sea pixel passes* (the **false-alarm probability**,
$P_{FA}$) stays about the same.

### Why k = 5 failed and k = 12 works (real numbers)
Expected false alarms = $P_{FA}$ × number of sea pixels (≈ 27 million here).

| k | If sea were Gaussian | Gamma, L = 4.4 (§3) | Observed on 20 Nov |
|---|---|---|---|
| 5 | 2.9·10⁻⁷ → ~8 px | 4.2·10⁻⁴ → ~11,000 px | **33,490 px** |
| 12 | ~0 | 1.6·10⁻⁹ → ~0 px | 3,251 px (mostly real targets) |

The Gaussian assumption underestimates false alarms by a factor of about 4,000. Real sea is
even heavier-tailed than Gamma (wind streaks and waves add "texture").
**Lesson: pick thresholds from the real distribution, not from a habit.**

---

## 8. Grouping pixels and the object centre

Touching detected pixels (8-connectivity: diagonals count) form one object.
Its position is the **intensity-weighted centre of mass**:

$$\bar r = \frac{\sum_i I_i\,r_i}{\sum_i I_i}, \qquad \bar c = \frac{\sum_i I_i\,c_i}{\sum_i I_i}$$

Brighter pixels pull the centre toward them. That's usually the ship's strongest
reflector (superstructure), which is more stable than the blob's edge.

---

## 9. Pairing detections with AIS: the assignment problem

We have *D* detections and *S* AIS ships, with distance $d_{ij}$ in metres.
We want pairs where each detection and each ship is used **at most once**,
minimising the total distance:

$$\min \sum_{i,j} d_{ij}\,x_{ij} \quad \text{with } x_{ij}\in\{0,1\},\ \textstyle\sum_j x_{ij}\le 1,\ \sum_i x_{ij}\le 1$$

The **Hungarian algorithm** (`linear_sum_assignment`) solves this exactly.

**Why not just "nearest ship"?** Greedy can be wrong. Detections at x = 0 and
x = 100 m, ships at 50 m and 400 m:
- Greedy: det(100)→ship(50) costs 50, which leaves det(0)→ship(400) at 400. **Total 450 m.**
- Optimal: det(0)→ship(50) costs 50 and det(100)→ship(400) costs 300. **Total 350 m.**

(This is exactly the case in `test_match_ais_one_to_one_with_distance_limit`.)
Pairs farther apart than 1 km get cost 10⁹, so they're never chosen, and they're
dropped afterwards.

Distance: in UTM metres, $d = \sqrt{\Delta x^2 + \Delta y^2}$ (`np.hypot`).

---

## 10. Coordinates, map grids and reprojection

- **WGS84 lat/lon (EPSG:4326)**: angles on the globe. One degree of longitude isn't a fixed distance (at 55.7 °N it's ~63 km, versus ~111 km for latitude).
- **UTM zone 33N (EPSG:32633)**: a flat projection in **metres** (easting x, northing y), accurate within its 6°-wide zone. That makes "10 m pixels" and "1 km radius" meaningful.

**Affine transform**: a regular grid maps pixel (row, col) to map (x, y) with

$$x = x_0 + (c + 0.5)\cdot 10, \qquad y = y_0 - (r + 0.5)\cdot 10$$

($x_0, y_0$ = top-left corner. The minus sign is there because rows go *down* while northing goes *up*. The +0.5 points at the pixel centre.)

**Ground control points (GCPs)**: the raw radar image is *not* a regular grid.
It carries a lattice of (row, col) → (lon, lat) tie points. GDAL fits a smooth
**polynomial** through them, roughly

$$\text{lon} \approx a_0 + a_1 c + a_2 r + a_3 c r + \dots$$

and uses it (and its inverse) to find, for each output map pixel, where to
read in the radar image.

**Bilinear resampling**: that read position is usually between 4 pixels.
With fractional offsets $u, v \in [0,1)$:

$$I = (1-u)(1-v)\,I_{00} + u(1-v)\,I_{01} + (1-u)v\,I_{10} + uv\,I_{11}$$

**AOI coverage**: $\text{coverage} = \dfrac{\text{area}(\text{footprint} \cap \text{box})}{\text{area}(\text{box})}$.

---

## 11. Why moving ships appear shifted (Doppler azimuth shift)

The satellite works out *along-track* position (azimuth) from the **Doppler
frequency** of the echo, which changes as the satellite flies past a target. If the
target itself moves toward or away from the radar with speed $v_r$, its
Doppler gets an extra shift, and the processor places it at the wrong azimuth:

$$\Delta x \approx -\frac{R}{V}\,v_r$$

- $R$ ≈ 850 km = distance satellite → ship
- $V$ ≈ 7,600 m/s = satellite speed
- So $R/V$ ≈ **112 m of shift per 1 m/s** of radial speed.

A ferry at 13 knots (6.7 m/s) moving mostly toward the radar can shift by
**several hundred metres** along the flight direction. For our descending pass
that's roughly north–south. That matches what we saw (median 125–140 m, up
to ~400 m), which is why the first matcher paired detections within **1 km** of the AIS point. The Doppler-aware matcher (§21) now predicts the shift instead.

The rule is derived and checked against 289 AIS-matched ships in §20 (slope 1.02).

---

## 12. Recall and precision (how we score the detector)

- **Recall** = found ships ÷ all real ships. On 20 Nov: 23 / 26 = **88%**.
- **Precision** = real ships ÷ everything we flagged. 23 / 100 = 23% *if* all
  77 unmatched objects were false. Many are fixed structures (wind turbines, bridge) or
  boats without AIS, so the true precision is higher. The next step
  (persistence across dates) will separate those.

Raising *k* trades recall for precision. We picked k = 12 because going from 5 to 12
cut objects from 2,654 to 169 while losing only 3 of 30 ships.

---

## 13. Finding fixed objects across images

**Idea:** a ship's position is effectively random from one image to the next, while a
turbine's position is fixed. Count, for each detection, how many **different
images** have a detection within radius *r* = 60 m.

**How unlikely is it for ships to fool this?** Suppose busy water has a density
of ρ ships per km². The chance that *some* ship happens to be within 60 m of a
given spot in one image is about

$$p \approx \rho \cdot \pi r^2 = \rho \cdot \pi (0.06\ \text{km})^2 \approx 0.011\,\rho$$

Even in a shipping lane with ρ = 1 ship/km², p ≈ 1%. Being there by chance in 3
images out of 11 is then roughly $\binom{11}{3} p^3 \approx 165 \times 10^{-6} \approx 0.02\%$.
A turbine, though, is there 11 times out of 11. So "≥ 3 scenes" separates them cleanly.
(Ferries in port do repeat, but the coastal mask already removes ports.)

**k-d tree:** comparing every detection with every other one costs N² operations.
A k-d tree splits the plane in halves again and again (alternately along x and y),
so a "neighbours within r" query only looks into nearby boxes. That's
~log N steps instead of N.

---

## 14. Why the median (and not the mean) across dates

For one pixel we have 11 values, one per date. Suppose the sea pixel is ~38 dB on
10 dates, but a ship sits on it once at 70 dB:

- **Mean** in power: the single ship is ~1,500× brighter, so it drags the average up by
  ~+20 dB → it looks like land/clutter.
- **Median** (the middle value after sorting): still ~38 dB. One extreme value
  can't move it.

The median ignores anything present in fewer than half the dates: ships,
a windy day, a wet field after rain. It keeps what's there most of the time.
That's exactly what a land/sea map should show. (In statistics this is called a
**robust** estimator: its "breakdown point" is 50%, versus 0% for the mean,
where one bad value can move it arbitrarily far.)

**Result on our data:** per-image masks gave 14–42% "sea". The shared mask gives
42% on every date, the detections on land disappeared, and the AIS ships found on open
sea went from 238 of 273 (87%) to **295 of 329 (90%)**.

---

## 15. Normalising the input

The network multiplies inputs by weights that start small and random (around ±0.1).
If raw chips (values around 48 dB) went in, every first-layer output would be huge
and the gradients would explode or vanish. So each chip becomes

$$z = \frac{x - \operatorname{median}(x)}{10}$$

The sea goes to ≈ 0 and a ship 20–30 dB above the sea goes to +2…+3. Using the
**median** of the chip (not of the whole image) also removes the wind:
a windy day lifts all sea pixels by a few dB, and the median moves with them (see §14 on why the median is robust).

---

## 16. What a convolutional network computes

**Convolution.** A 3×3 filter has 9 weights $w_{ij}$ and a bias $b$. At every
pixel it computes

$$y(r,c) = b + \sum_{i=-1}^{1}\sum_{j=-1}^{1} w_{ij}\, x(r+i,\,c+j)$$

so the **same 9 weights** are reused at every position. A filter that has
learned "bright line running north-east" fires wherever such a line is. With 16
input maps the filter has 16×9 weights and sums over all of them.

**ReLU:** $\max(0, y)$. Without it, stacked layers would collapse into one
linear operation, and linear operations can't separate "long and thin" from
"short and round".

**Max-pooling 2×2** keeps the largest of 4 values. After 3 poolings one number
summarises a 16×16 pixel area (160 m), which is the size of a ship.

**Batch normalisation:** for each filter, over a batch,
$\hat y = \gamma\,\frac{y - \mu_{batch}}{\sigma_{batch}} + \beta$, with $\gamma,\beta$ learned.
At test time the stored running averages of μ and σ are used instead.

**Learning = gradient descent.** The loss $L$ is a number that is large when the
guesses are bad. Back-propagation (the chain rule of calculus, applied layer by
layer) gives $\partial L / \partial w$ for every weight. Then every weight takes a small step downhill:

$$w \leftarrow w - \eta\, \frac{\partial L}{\partial w}$$

where η is the **learning rate**. **Adam** is a refinement: it keeps a running mean
of each weight's gradient (momentum, to smooth the noise of small batches) and of
its square (so each weight gets its own step size).

**Cosine schedule:** $\eta_t = \tfrac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$
for epoch $t$ of $T$. It starts at η₀ = 3·10⁻⁴ and glides to 0, so the last epochs
make tiny adjustments instead of jumping around.

---

## 17. Softmax and cross-entropy (the class error)

The class head gives 4 scores $s_k$. **Softmax** turns them into probabilities:

$$p_k = \frac{e^{s_k}}{\sum_j e^{s_j}}$$

Scores (2, 0, 0, −1) become (0.80, 0.11, 0.11, 0.04). The **cross-entropy** loss for
a chip whose true class is $t$ is

$$L_{class} = -\,w_t \log p_t$$

If the model gives the true class 0.80, the loss is 0.22. At 0.04 it's 3.2. Confident
wrong answers are punished hardest. $w_t$ is the **class weight**:

$$w_k = \frac{N}{K\, n_k}$$

(N chips, K = 4 classes, $n_k$ chips of class k). With our training set, Cargo (104 chips) gets
0.51 and Passenger (19 chips) 2.78. A Passenger mistake costs as much as about 5.5 Cargo
mistakes, so ignoring the small classes no longer pays.

---

## 18. Predicting length on a log scale, and the Huber loss

Lengths run from 5 m to 274 m. If the network predicted metres directly, a
40 m error on a 250 m tanker and a 40 m error on a 15 m tug would count the same. But the first is
a 16% error and the second is 270%. On the log scale

$$\log \hat L - \log L = \log \frac{\hat L}{L}$$

is a **relative** error: a 10% overestimate costs ≈ 0.095 whatever the ship's size.

The **Huber** (smooth L1) loss on $d = \log\hat L - \log L$:

$$h(d) = \begin{cases} \tfrac12 d^2 & |d| < 1 \\ |d| - \tfrac12 & |d| \ge 1 \end{cases}$$

It's quadratic for small errors (smooth, precise) and linear for big ones, so a single
wrong AIS length (transponders sometimes send nonsense) can't dominate the training.
The total loss is $L_{class} + \lambda\, h$, with λ = `--length-weight` = 1.

---

## 19. Honest testing: splitting by date, validation, baselines

**Why by date.** The same ferry crosses the Øresund in almost every image. With a
random split, the test set would contain ferries the network already saw in
training, and the score would measure memory, not skill. Holding out whole
dates (11-12, 11-19, 11-20 → 65 chips) asks the real question: *how well does it
do on a day it has never seen?* That's the situation when the model is used on a new strait.

**Why a separate validation set.** Every choice made by looking at test scores
(learning rate, number of epochs…) leaks a little of the test set into the model.
So choices were made with the test dates **removed** (`--drop-dates`), scoring on
two other dates (10-31, 11-07). The test dates were used **once**, at the end.

**Why baselines.** 46% accuracy sounds bad, but it's what "always say Cargo" gets.
A score is only meaningful next to the simplest rule that needs no learning.

**Small-sample noise.** With n = 65 test chips, an accuracy p has a standard error of

$$\sqrt{\frac{p(1-p)}{n}} = \sqrt{\frac{0.4 \cdot 0.6}{65}} \approx 6\%$$

so 40% means "somewhere around 28–52%". The validation runs (about 50 chips) moved by
10 points just from changing the number of epochs. With this little data, differences of
a few points are noise.

**First results (run 1, 211 training chips):**

| | model | simple rule |
|---|---|---|
| class accuracy | 40% | 46% (always Cargo) |
| balanced accuracy | 39% | 25% (chance) |
| median length error | 28 m | 32 m (always median), 29 m (bright spot × 10 m) |

The network picks up some signal: it is well above chance on the rarer classes, and best on
"Other" (7 of 9), which are mostly small boats. It doesn't yet beat the simple rules
overall. The training curves show the usual sign of **too little data**: training
accuracy keeps rising while test accuracy stays flat. The cure is more examples.

**Run 2 (46 images, Doppler-matched labels, 2026-12-14).** 35 more dates (Aug–Nov 2026)
gave 1196 chips (Cargo 581, Tanker 185, Passenger 103, Other 327), up from 276.

| | run 1 | run 2A (same 3 test dates) | run 2B (10 November dates held out) |
|---|---|---|---|
| training / test chips | 211 / 65 | 1131 / 65 | 998 / 198 |
| class accuracy | 40% | 45% | 48% |
| always Cargo | 46% | 46% | 54% |
| balanced accuracy (chance 25%) | 39% | 43% | 45% |
| median length error | 28 m | 21 m | 26 m |
| always median length | 32 m | 28 m | 28 m |

With n = 198 the standard error is $\sqrt{0.45 \cdot 0.55/198} \approx 3.5\%$, so run 2B's
balanced accuracy is clearly above chance, and the length head now beats both simple rules.
The class head still doesn't beat "always Cargo" on plain accuracy. Unlike run 1, training
accuracy also stops near 65%: the network can't separate the classes well even on chips it
has seen. So more data alone is not enough. At 10 m pixels, a 150 m cargo ship and a
150 m tanker look nearly the same. Next steps: radiometric calibration (σ⁰ instead of DN),
adding the VH channel, and giving the model the measured length and context as inputs.

---

## 20. The Doppler speed check: measuring a ship's speed from its shift

Section 11 stated the rule $\Delta x = -R\,v_r/V$. Here it is derived, tested
against AIS on 289 matched ships, and turned around to measure speed from the image alone.

### Where the shift comes from

The radar measures the **phase** of each echo, and the phase depends on the distance
$R(t)$ to the target: $\varphi(t) = -4\pi R(t)/\lambda$ (the pulse goes there and
back, hence $2 \times 2\pi$). Phase changing in time is a frequency, the **Doppler frequency**:

$$f(t) = \frac{1}{2\pi}\frac{d\varphi}{dt} = -\frac{2}{\lambda}\frac{dR}{dt}$$

**A still target.** The satellite flies past at speed $V_{\text{eff}}$ (effective, see below).
Take $t=0$ at closest approach, distance $R_0$. By Pythagoras
$R(t) = \sqrt{R_0^2 + V_{\text{eff}}^2 t^2} \approx R_0 + \dfrac{V_{\text{eff}}^2 t^2}{2R_0}$, so

$$f(t) = -\frac{2V_{\text{eff}}^2}{\lambda R_0}\,t = K_a\,t, \qquad K_a = -\frac{2V_{\text{eff}}^2}{\lambda R_0}$$

The Doppler sweeps **linearly** from positive (approaching) to negative (receding).
$K_a$ is the **azimuth FM rate**. The processor places each target at the moment its
Doppler crosses **zero**: that's the "zero-Doppler" geometry of Sentinel-1.

**A moving target.** If the ship also moves along the line of sight with speed
$v_r$ (positive = range growing = moving **away** from the radar), $dR/dt$ gains $v_r$:

$$f(t) = K_a\,t - \frac{2v_r}{\lambda}$$

The extra term $f_D = -2v_r/\lambda$ is the ship's own Doppler. The zero crossing moves to

$$t^* = \frac{2v_r}{\lambda K_a} = -\frac{R_0\,v_r}{V_{\text{eff}}^2}$$

In that time the zero-Doppler line moves over the ground at speed $V_g$ (slower than
the satellite, because the ground is closer to the Earth's centre), so the ship is drawn

$$\Delta x = V_g\,t^* = -\frac{R_0\,v_r\,V_g}{V_{\text{eff}}^2}$$

For a curved orbit, $V_{\text{eff}}^2 \approx V\,V_g$ ($V$ = satellite speed), and $V_g$ cancels:

$$\boxed{\Delta x = -\frac{R}{V}\,v_r}$$

The shift is measured along the flight direction. **Toward the radar ($v_r<0$) means pushed
forward. Away from it means pushed back.**

**Checking with the scene's own numbers** (10-02, a detection near the middle):
$V$ = 7,588 m/s, $V_g$ = 6,764 m/s, $\lambda$ = 5.547 cm, $R$ = 841.8 km. Then
$2VV_g/(\lambda R)$ = 2,198.6 Hz/s, and the annotation file gives $K_a$ = −2,198.9 Hz/s.
They agree to 0.02%, so the simple $R/V$ form is exact enough. $R/V$ = **111 m of shift per m/s**
(106–121 m per m/s across the images).

### Radial speed from AIS

AIS gives speed over ground (SOG, knots) and course (COG, degrees from north). As a vector,
$\mathbf v = \text{SOG}\cdot 0.5144\,(\sin \text{COG},\ \cos \text{COG})$ (east, north, in m/s).

Only the **ground-range** part changes the distance to the radar. The radar looks down
at an angle (incidence $\theta$, 30–42° for our ships), so only $\sin\theta$ of that motion is along
the line of sight:

$$v_r = (\mathbf v \cdot \hat{\mathbf r})\,\sin\theta, \qquad \hat{\mathbf r} = \text{heading} + 90^\circ$$

Sentinel-1 looks to the **right** of its track, hence $+90°$. The geolocation grid confirms it:
the direction in which slant range grows is heading + 90.1°.

**Worked example.** Descending pass, heading −166.7° (flying SSW), so the radar looks
toward −76.6° (WNW). A ferry at 12 kn (6.2 m/s) sailing due east (90°):
$\mathbf v\cdot\hat{\mathbf r} = 6.2\cos(90 - (-76.6)) = 6.2\cos 166.6° = -6.0$ m/s (toward the radar).
At $\theta$ = 35°, $v_r = -6.0 \times 0.574 = -3.45$ m/s, so
$\Delta x = 111 \times 3.45$ ≈ **+380 m forward** (to the SSW).

### Splitting the observed offset

Offset = detection − AIS position, both in UTM metres. Rotate it into the satellite's frame:

$$\Delta_{az} = \Delta\mathbf x \cdot \hat{\mathbf a}, \qquad \Delta_{rg} = \Delta\mathbf x \cdot \hat{\mathbf r}$$

with $\hat{\mathbf a}$ the flight direction. Only $\Delta_{az}$ should depend on $v_r$. $\Delta_{rg}$ is the
**control**: it measures everything else (detector error, AIS error) and should look like noise.

Two details that matter at this precision:
- **Grid north ≠ true north.** In UTM zone 33 at 12.5° E, grid north is rotated about 2° from
  true north. COG is a true bearing. The code moves the ship 100 m along its course on the
  ellipsoid and projects both points, so the velocity is in the same grid as the image.
- **Each ship has its own time.** A scene takes ~25 s. A ship at the top is imaged several
  seconds before one at the bottom (median 3.8 s from the middle). At 10 m/s that's tens
  of metres, so AIS is interpolated at each detection's own zero-Doppler time (read from the grid).

### Fitting: is the slope 1?

Plot observed $\Delta_{az}$ against predicted $-Rv_r/V$. If the physics is right, the points lie on
$y = x$. The fit uses **Theil–Sen**: the slope is the **median of the slopes between all pairs
of points**. A few wrong matches can't drag it, unlike least squares (it tolerates up to ~29%
bad points). The 95% interval comes from the **bootstrap**: draw 289 pairs at random *with
replacement*, refit, repeat 2,000 times, and keep the middle 95% of the slopes.

**Outliers** are flagged with a **robust z-score**: $z = (r - \text{median})/(1.4826\cdot\text{MAD})$,
with MAD = median absolute deviation. 1.4826 makes the MAD equal the standard deviation
for normal data. $|z| > 3.5$ is an outlier.

### Results (11 images, 289 pairs, run 2026-12-13)

| | value |
|---|---|
| slope (Theil–Sen) | **1.022**, 95% CI [1.000, 1.046] |
| intercept | +8 m, CI [−1, 14] |
| Pearson r | 0.79 (all), 0.98 (without outliers) |
| Spearman ρ | 0.87 |
| outliers | 11 (3.8%) |
| $v_r$ error, SAR vs AIS (no outliers) | RMSE **0.31 m/s = 0.60 kn**, bias −0.01 m/s |
| spread of azimuth offset / residual / range offset | 115 / 29 / 22 m (robust sd) |
| stationary ships (SOG < 0.5 kn, n = 67) | median az +3 m, range −7 m |
| slope by pass | ascending 0.99, descending 1.07 |

**The model holds.** The slope is 1 within its uncertainty, and the sign convention above is
confirmed by the data (with the opposite sign the slope would be −1). Removing the Doppler
shift shrinks the along-track scatter from 115 m to 29 m, close to the 22 m of the range control.
Ships standing still show a bias of only a few metres, less than a pixel, so the image's
geolocation is good.

### Figures (catalogue with full descriptions: [`figures.md`](figures.md))

- `outputs/doppler_predicted_vs_observed.png`: how far each ship appears from its AIS position along the
  satellite track, against the shift the Doppler formula predicts from its AIS speed. The points follow the
  1:1 line (slope 1.02, 95% CI 1.00–1.05), so the formula Δx = −R·v_r/V explains the shift.
- `outputs/doppler_speed_sar_vs_ais.png`: each ship's line-of-sight speed measured from the radar image alone
  (by inverting its along-track shift), against the same speed computed from AIS. They agree within
  0.31 m/s (0.60 kn) RMSE, without outliers.
- `outputs/doppler_residuals.png`: what is left of the offsets once the predicted Doppler shift is removed.
  It's about as narrow as the across-track control (29 m vs 22 m robust sd) and doesn't depend on ship speed,
  so the formula removes the speed-related shift.

### Error propagation and the precision floor

$v_r = -\Delta_{az}\,V/R$. The relative errors of $V$ and $R$ are below 0.1%, so almost all the
error comes from the offset:

$$\sigma_{v_r} = \frac{V}{R}\,\sigma_{\Delta}, \qquad
\sigma_{\Delta}^2 = \sigma_{\text{detector}}^2 + \sigma_{\text{AIS}}^2 + \dots$$

- **One pixel** (10 m) → $10/111$ = **0.09 m/s = 0.17 kn**. This is the resolution limit.
- **Measured noise**: the range control has a robust sd of 22 m, i.e. 0.20 m/s (0.38 kn) at 1σ.
  So the smallest $v_r$ we can call "moving" at 2σ is about **0.4 m/s ≈ 0.8 kn** of line-of-sight speed.
- The observed RMSE (0.31 m/s) is a bit bigger: the azimuth residual (29 m) has extra error
  that the range doesn't. One likely source is below.

### The inversion: speed from the image alone

$$v_r = -\frac{V}{R}\,\Delta_{az}$$

To use it without AIS, you need $\Delta_{az}$, the distance from the bright ship to where it
*really* is. In practice that's the ship's **wake**: the wake is still water and isn't shifted,
so the ship appears beside its own wake. Even then you get only **one component**:
$v_{\text{ground range}} = v_r/\sin\theta$. Motion along the track is invisible to Doppler.
For the full speed you need the course too (from the wake direction or the hull's axis):
$\text{SOG} = v_{\text{ground range}} / \cos(\text{COG} - \text{range bearing})$, which blows up
when the ship sails parallel to the track.

### Surprise: AIS lags the image by ~3–4 seconds

Without outliers, the offsets grow with the ship's speed in **both** directions:
- range offset vs ground-range speed: slope **3.2 s**;
- azimuth residual vs along-track speed: slope **4.2 s**.

A slope in seconds means the ship is *ahead of its AIS position along its own course*, by
3–4 seconds of sailing. That's what you would see if the AIS timestamps were a few seconds late
(for example, the time the shore station received the message rather than the GPS fix time).
At 10 m/s that's 30–40 m. It would explain why the azimuth residual (29 m) is wider than the range one (22 m).
Correcting it is a possible next step.

---

## 21. The Doppler-aware matcher: Mahalanobis gate, chi-square threshold, likelihood fit

The old matcher pairs each detection with the nearest AIS ship within 1 km. §20 showed a moving ship
is drawn up to ~500 m along the track from its AIS position, so "nearest" can be the wrong blob,
and 1 km is both too big (for a ship standing still, ±60 m would do) and too small (for a fast ship with
no course, the shift can reach ~1 km). The new matcher **predicts where each ship should appear** and
**how uncertain that prediction is**, and pairs by how many "sigmas" apart detection and prediction are.

### The prediction

For each AIS ship, at the moment the radar imaged it:

$$\mathbf p = \mathbf x_{\text{AIS}} + \Big(-\frac{R}{V}v_r + b_{az}\Big)\hat{\mathbf a} + b_{rg}\,\hat{\mathbf r} \;\;[+\;\tau\,\mathbf v \text{ if the lag correction is on}]$$

$\hat{\mathbf a}$ = flight direction, $\hat{\mathbf r}$ = range direction, $b$ = small fitted biases, $\tau$ = AIS lag (below).

### The uncertainty: a covariance ellipse

The error of $\mathbf p$ is described by a 2×2 **covariance matrix** $\Sigma$ in (along, across) coordinates.
Independent errors add their covariances:

$$\Sigma = \underbrace{\begin{pmatrix}\sigma_{az0}^2 & 0\\ 0 & \sigma_{rg0}^2\end{pmatrix}}_{\text{position noise}}
+ \underbrace{\Big(\frac{R}{V}\Big)^2\sigma_{v_r}^2\begin{pmatrix}1&0\\0&0\end{pmatrix}}_{\text{error of the shift}}
+ \underbrace{\sigma_\tau^2\,\mathbf v\mathbf v^{\mathsf T}}_{\text{lag spread}}$$

- **Position noise**: detector centroid, GPS, where the AIS antenna sits on the hull.
- **Error of the shift**: $v_r = s\cos\alpha\,\sin\theta$ ($s$ = speed, $\alpha$ = angle between course and range
  direction). By error propagation (first-order Taylor),
  $\sigma_{v_r}^2 = \sin^2\theta\,[\cos^2\alpha\;\sigma_{s}^2 + s^2\sin^2\alpha\;\sigma_{\text{COG}}^2]$:
  a speed error matters when the ship sails across the track, a course error when it sails along it.
  The shift error is purely **along-track**, hence the matrix with a single 1.
- **Lag spread**: an unknown time error $\delta t$ displaces the ship by $\mathbf v\,\delta t$, *along its own course*,
  so it adds $\sigma_\tau^2 \mathbf v \mathbf v^{\mathsf T}$, a thin ellipse pointing along the course.
  If the mean lag $\tau$ is not corrected, its full size counts as error: $\sigma_\tau^2 \to \sigma_\tau^2 + \tau^2$.

**No course or no speed.** Then the shift can be anything between $-a$ and $+a$, with
$a = \frac{R}{V} s_{\max}\sin\theta$ ($s_{\max}$ = the reported speed, or 30 kn with no speed at all). A uniform
spread on $[-a, a]$ has variance $a^2/3$, so that is added along-track and the predicted shift is 0. This
makes an ellipse stretched along the track (e.g. ±400 m at 12 kn), but still narrow across it.

### Mahalanobis distance

With offset $\mathbf r$ = detection − prediction, split into along/across parts $(a, b)$:

$$d^2 = \mathbf r^{\mathsf T}\Sigma^{-1}\mathbf r = \frac{\Sigma_{rr}a^2 - 2\Sigma_{ar}ab + \Sigma_{aa}b^2}{\Sigma_{aa}\Sigma_{rr} - \Sigma_{ar}^2}$$

(the inverse of a 2×2 matrix written out). It measures distance **in sigmas, along each axis of the ellipse**:
100 m along-track for a fast ship whose shift is uncertain can be "1σ", while 100 m across-track for a moored
ship is "5σ". With a diagonal $\Sigma$ it is just $(a/\sigma_a)^2 + (b/\sigma_b)^2$.

### The gate: chi-square with 2 degrees of freedom

If the model is right, a *correct* pair's $(a, b)$ is a 2-D Gaussian, and then $d^2$ follows a **chi-square
distribution with 2 degrees of freedom**. For 2 dof it has a simple form: $P(d^2 \le g) = 1 - e^{-g/2}$, so the
threshold that keeps a fraction $p$ of correct pairs is

$$g = -2\ln(1-p) = -2\ln(0.001) = 13.8 \quad (p = 99.9\%), \qquad \sqrt{g} = 3.7\sigma$$

Why a chi-square gate and not a hard cap (say 300 m)? A single cap can't fit both cases: it would be 15σ for a
ship standing still (letting in junk) and would cut off fast ships with no course, whose shift can be 1 km.
The chi-square gate scales with each ship's own uncertainty. It has a clear meaning: it loses about 1 correct
pair in 1,000 (≈ 0.3 of our 280). No extra hard cap is needed: the largest ellipse (30 kn, no course) is about ±1 km along-track.

### How this enters the Hungarian assignment

The cost of pairing detection $i$ with ship $j$ is −2 × log-likelihood, relative to a ship with only position noise:

$$c_{ij} = d^2_{ij} + \ln\frac{\det\Sigma_j}{\det\Sigma_0}, \qquad \Sigma_0 = \mathrm{diag}(\sigma_{az0}^2, \sigma_{rg0}^2)$$

The $\ln\det$ term matters. Without it, a ship with a huge ellipse (no course) would be "close" to everything
and steal detections from ships with sharp predictions. With it, a vague prediction has to fit much better
to win. Pairs outside the gate get an infinite cost.

Each detection also gets its own **"stay unpaired" column**, costing exactly $g$. The Hungarian algorithm
(§9) then never forces a detection onto a bad pair just because it must assign every row. Leaving a detection
alone costs as much as a pair right at the edge of the gate. It is the textbook way to run an assignment with
"no match" allowed: the cost matrix is $[\,C \mid D\,]$ with $D$ = $g$ on the diagonal and ∞ elsewhere.

### Fitting the noise model: maximum likelihood

The sigmas, biases and lag are not guessed: they are fitted to the 278 correct pairs of §20 (outliers removed)
by **maximum likelihood**, i.e. choosing the values that make the observed offsets most probable:

$$-\ln L = \sum_i \tfrac12\big[d_i^2 + \ln\det\Sigma_i\big] + \text{const}$$

and minimising it numerically (Nelder–Mead, restarted until it stops improving). The 95% intervals come from the bootstrap (§20).

| parameter | fit | 95% CI | meaning |
|---|---|---|---|
| $\sigma_{az0}$ | 18.6 m | 14.9–21.9 | position noise along track |
| $\sigma_{rg0}$ | 18.6 m | 16.7–20.5 | position noise across track |
| $b_{az}$ | +4.9 m | 2.7–7.8 | mean offset along track |
| $b_{rg}$ | −11.3 m | −13.9 to −8.9 | mean offset across track |
| $\tau$ | **3.6 s** | 2.5–4.7 | mean AIS lag: the ship is ahead of its AIS position |
| $\sigma_\tau$ | 6.8 s | 5.6–8.1 | ship-to-ship spread of the lag |
| $\sigma_{\text{COG}}$ | 2° | fixed | can't be told apart from $\sigma_\tau$ (both grow with speed), so set to a typical GPS value |
| $\sigma_s$ | 0.1 kn | fixed | AIS speed resolution |

**Is the lag real? A likelihood-ratio test.** Fit again with $\tau$ forced to 0. Twice the difference in
$-\ln L$ follows a chi-square with 1 degree of freedom (one parameter removed) if the lag isn't real:
$2\Delta = 2(2590.6 - 2572.0) = 37.3$, $p = 10^{-9}$. **The lag is real**, and it matches §20's rough 3–4 s.
The spread $\sigma_\tau$ = 6.8 s is large: it is better read as "position error that grows with speed" (≈ 40 m at 12 kn)
than as clocks really differing by 7 s.

**Apply the lag in the matcher?** It tightens the residuals (median 27 → 23 m, 90th percentile 67 → 58 m),
but changes the pairing of only 1 detection of 1,113. So it stays **off by default** (`apply_lag = false`),
and its size is counted as uncertainty instead.

### Results on the 11 images (`scripts/compare_matchers.py`)

| | old (nearest, 1 km) | new (Doppler-aware) |
|---|---|---|
| pairs | 295 | 281 |
| kept (same detection, same ship) | | 273 |
| ship moved to another detection | | 8 |
| detection given a different ship | | 0 |
| dropped (outside the gate) | | 14 |
| §20 outliers fixed | | 8 of 11 |
| distance to (predicted) position, median / 90% / max | 82 / 319 / 955 m (raw AIS) | 27 / 67 / 169 m |
| same, old pairs vs the Doppler prediction | 30 / 88 / 1,262 m | |
| CNN chips: class labels changed | | 0 (12 leave, 8 join) |

In the Øresund, ships are far enough apart that the old matcher never gave a detection the **wrong ship**.
What it got wrong was **which blob**: all 8 re-pairings are the same ship split into two detections 68–120 m
apart (bright hull and a fainter fragment: sidelobe, superstructure or wake). The old matcher took the blob nearest
the AIS point. The new one takes the blob at the predicted shift, which in 7 of 8 cases is the bigger one
(e.g. 146 vs 9 pixels). So the chips get centred on the hull. Of the 14 dropped pairs, 7 are §20's outliers and 9 are moored boats flagged "static" (3 are both);
the last one is a passenger ship whose detection was 140 m off its prediction. Crowded straits, with more ships close together, are where wrong-ship pairs should start to appear.

---

## 22. Radiometric calibration: from DN to σ0

The satellite stores each pixel as a **digital number** (DN), an amplitude. How bright a DN is depends on
the target *and* on the instrument: the antenna gain changes across the 250 km swath (ships near the
swath edge look dimmer), and two satellites (S1C, S1D) are not exactly alike. The product ships a
look-up table A (one value every 40 columns and ~1000 rows) that undoes this:

$$\sigma^0 = \frac{DN^2}{A^2}, \qquad \sigma^0_{dB} = 10\log_{10}\sigma^0 = 20\log_{10}DN - 20\log_{10}A$$

σ0 ("sigma-nought") is the radar cross-section per square metre of ground: a physical number that means
the same at any point of any image. Typical values here: calm sea in VV about −16 dB, in VH about −28 dB;
a big ship's brightest pixel about 0 to +20 dB.

**Worked numbers.** DN = 400, A = 500: σ0 = 160000 / 250000 = 0.64, i.e. −1.9 dB. The old input
was 20·log10(400) = 52.0 dB. The difference, 20·log10(500) = 54.0 dB, is the gain we remove.

**Why it might change little.** Across one 640 m chip, A barely changes (it varies over kilometres).
So `20·log10 A` is almost a constant per chip, and subtracting the chip median (§15) removes it anyway.
Calibration only adds information if we **keep the absolute level**: then a ship 10 dB brighter than
another really reads as 10 dB brighter, wherever it sits. That's the `--norm absolute` option:
(σ0_dB − typical sea dB) / 10.

## 23. Two polarisations as two input layers

Sentinel-1 sends vertically polarised pulses and records two echoes at once: **VV** (received vertical)
and **VH** (received horizontal). Smooth sea mostly returns VV; VH needs the wave to be "twisted", which
happens on rough, multi-bounce structures such as ship superstructure, cranes and containers. So the
VH/VV ratio carries information about *what kind* of structure is reflecting.

For the network, the chip becomes a stack of 2 images, shape (2, 64, 64). A first-layer filter then has
2 × 3 × 3 = 18 weights instead of 9:

$$\text{out}(r,c) = b + \sum_{\text{layer}=1}^{2} \sum_{i,j=-1}^{1} w_{\text{layer},i,j}\, x_{\text{layer}}(r+i, c+j)$$

It can learn "bright in VV *and* bright in VH" (positive weights on both) or "bright in VV but not VH"
(opposite signs). The rest of the network is unchanged; the total grows by 16 × 9 = 144 weights.

## 24. Measuring a ship's length and width from the blob, and joining numbers to the network

**Length from spread.** Take the bright pixels of the ship. Their positions have a 2×2 covariance matrix;
its eigenvalues λ1 ≥ λ2 are the variances along the object's long and short axes, whatever its heading.
For a uniform bar of length L, positions are spread evenly over [−L/2, L/2], with variance

$$\operatorname{Var} = \frac{1}{L}\int_{-L/2}^{L/2} x^2\,dx = \frac{L^2}{12} \quad\Rightarrow\quad L = \sqrt{12\,\lambda_1}$$

Pixels are 10 m squares, not points. A row of n pixels has variance (n² − 1)/12 in pixel units, so
we add 1 inside the root: L = 10 m × √(12 λ1 + 1). Check: 20 pixels in a row → λ1 = 399/12 →
√(399 + 1) = 20 → 200 m. A single pixel (λ = 0) → 10 m. Same for the width with λ2.

On the training ships, log(measured length) correlates with log(AIS length) at r = 0.85
(the detector's old "bright-pixel size" gave 0.80). It overestimates width, because the radar
smears bright targets (sidelobes, the moving-ship blur), but it's consistent, and the network can learn the correction.

**Standardising.** The two numbers enter as z = (log m − mean) / sd, with mean and sd from the training
ships only. Then they're on the same 0 ± 1 scale as the image features, and no single input dominates the first steps of training.

**Joining.** The convolutions turn the chip into 64 numbers f1…f64. We append z_length, z_width and the
final layer computes, for each class k,

$$\text{score}_k = b_k + \sum_{i=1}^{64} w_{k,i}\,f_i + v_{k,1}\,z_\text{length} + v_{k,2}\,z_\text{width}$$

So "longer → more likely Tanker or Cargo" becomes a single weight v the network can learn directly,
instead of having to work out length from pixel patterns.

## 25. Error bars: seeds and the bootstrap

Two different things make a score uncertain.

**Training noise (seeds).** The same data and code give a slightly different network every time,
because the starting weights, the shuffling and the augmentation are random. We train 5 times (seeds
0–4) and report the mean and the standard deviation across seeds,
$s = \sqrt{\tfrac{1}{n-1}\sum (x_i - \bar x)^2}$.

**Test-set noise (bootstrap).** With only 198 test ships, a different set of 198 ships would give a
different score. We can't get new November images, so we *imitate* new test sets: draw 198 ships from
the 198 **with replacement**, compute the score, repeat 2000 times. The 2.5th and 97.5th percentiles of
those 2000 scores are a 95% interval. For accuracy this agrees with the formula in §19:
√(0.5 · 0.5 / 198) ≈ 3.6%, so ± 7 points at 95%. The bootstrap also works for scores without a formula,
like balanced accuracy or the median length error.

**Reading a comparison.** Two runs use the *same* 198 ships, so their difference is less noisy than
each interval suggests (the shared ships cancel). Still, a difference smaller than about one seed sd is
not evidence of anything.

## 26. Paired comparison: is run B really better than run A?

Each run's own 95% interval is about ± 7 points wide (§25), so two runs' intervals nearly always
overlap. That doesn't mean they're equal. Both runs were scored on the **same** 198 ships, and most of
the interval's width comes from *which* ships are in the test set: a set with many easy ferries
flatters every model alike. So we resample the ships **once** and score both runs on the same draw,
then look at the difference:

$$\Delta^{(b)} = \text{score}_B(\text{draw } b) - \text{score}_A(\text{draw } b), \qquad b = 1 \dots 5000$$

The 2.5th and 97.5th percentiles of the Δ's give a 95% interval for the difference. The shared luck
cancels, so this interval is much narrower than either run's own. If it excludes 0, B's advantage is
unlikely to be test-set luck. The share of draws where B did *not* win reads like a one-sided p-value.

**Caveat.** We compared about 10 runs on the same test set. With 10 tries, one of them
can show "p < 0.05" by luck alone, so effects near the edge (p around 0.03) are suggestive, not proven.

## 27. The simple models: logistic regression, decision trees, forests, boosting

All four take the 9 numbers per ship (code-explained §29) instead of the pixels.

**Logistic regression.** For each class k, a weighted sum of the (standardised) numbers,
$s_k = b_k + \sum_j w_{kj} x_j$, then softmax and cross-entropy (§17): it's the CNN's last layer
alone, with hand-made inputs instead of learnt ones. It can only draw **straight** boundaries:
"more length *and* more VH → Tanker" is fine, "Tanker if length is between 150 and 250 m" is not.

**Decision tree.** A chain of yes/no questions on one number at a time ("log length > 4.4?"). At each
step it picks the question that best separates the classes (largest drop in **Gini impurity**,
$G = 1 - \sum_k p_k^2$, which is 0 when a group is all one class and 0.75 for 4 equal classes).
A depth-2 tree on length alone is our "length rule". It learnt cuts at **58 m, 87 m and 165 m**:
below 58 m → Other (tugs, fishing, pleasure), 58–87 m → Passenger, 87–165 m → mostly Cargo,
above 165 m → Tanker. That rule alone gets 42% balanced accuracy.

**Random forest.** 300 trees, each grown on a bootstrap resample of the ships and, at each split, allowed
to look at only a random subset of the numbers. Each tree overfits in its own way; their **vote**
averages the mistakes out (the variance of an average of n weakly related guesses shrinks roughly like 1/n).

**Gradient boosting.** Trees added one after another: tree t is fitted to what trees 1…t−1 still get
wrong (the gradient of the loss), and added with a small weight (learning rate 0.05). 200 small trees
(depth ≤ 3) build a flexible model one cautious step at a time.

**Which numbers matter (forest importances).** Measured length 0.19, width 0.14, number of bright pixels 0.13,
VV peak 0.13, contrast 0.10, VH peak 0.09, sea VV/VH 0.07 each, VH/VV ratio 0.06. Size dominates, but all
nine numbers carry some information.

## 28. Learning curves: would more data help?

Train on 25%, 50%, 75% and 100% of the training **dates** (3 random subsets each), always test on the same
198 November ships, and plot score against training size. A curve still climbing at the right edge says
"more data would help this model"; a flat curve says "this model has learnt what its input can give".

## 29. Results of steps 1–3 and the small-data study (2026-12-16)

Same 198 November test ships (9 dates) for everything; CNN runs are 5 seeds (mean ± seed sd);
the 95% intervals are the bootstrap of §25.

| run | accuracy | balanced accuracy | median length error |
|---|---|---|---|
| always Cargo / chance / always median | 53.5% | 25% | 28.5 m |
| baseline CNN (raw dB, VV, median removed) | 49.2 ± 1.5% | 45.5 ± 1.0% | 22.9 ± 2.0 m |
| step 1a: σ0, median removed | 48.0 ± 2.3% | 44.6 ± 1.5% | 22.1 ± 2.7 m |
| step 1b: σ0, absolute brightness | 54.2 ± 0.8% | 52.3 ± 2.2% | 17.6 ± 1.0 m |
| step 2: σ0 absolute, VV + VH | 56.0 ± 2.6% | 51.7 ± 1.5% | 16.4 ± 1.6 m |
| step 3: + measured length and width | 54.2 ± 1.3% | 51.2 ± 1.5% | 17.4 ± 1.8 m |
| step 2 without class weights | 62.5 ± 0.7% | 43.5 ± 1.0% | 16.0 ± 1.3 m |
| step 2 without augmentation | 59.0 ± 1.7% | 52.9 ± 1.0% | 19.6 ± 1.6 m |
| length rule (depth-2 tree) | 42.4% | 42.4% | 22.2 m |
| logistic regression, 9 numbers | 48.5% | 47.6% | 15.8 m |
| random forest, 9 numbers | 56.8 ± 0.6% | 48.2 ± 0.4% | **11.6 ± 0.1 m** |
| gradient boosting, 9 numbers | **57.6%** | 48.3% | 13.3 m |

Paired differences (§26, 95% intervals):

| comparison | Δ accuracy | Δ balanced acc. | Δ length error |
|---|---|---|---|
| σ0 median − baseline | −1.2 [−2.8, +0.5] | −0.9 [−3.1, +1.3] | −0.8 m [−2.3, +0.6] |
| **σ0 absolute − baseline** | **+5.1 [+0.6, +9.6]** | **+6.8 [+1.9, +11.8]** | **−5.3 m [−8.2, −2.3]** |
| VV+VH − VV (both σ0 absolute) | +1.7 [−3.0, +6.5] | −0.6 [−6.6, +5.4] | −1.2 m [−3.4, +0.6] |
| + length/width − without | −1.7 [−4.1, +0.6] | −0.5 [−2.7, +1.9] | +1.0 m [−0.4, +2.7] |
| no class weights − with | +6.6 [−0.4, +13.3] | **−8.2 [−13.4, −3.3]** | −0.4 m [−1.3, +1.2] |
| no augmentation − with | +3.0 [−0.8, +7.1] | +1.3 [−2.8, +5.8] | **+3.2 m [+1.4, +4.8]** |
| forest − best CNN | +0.8 [−6.1, +7.6] | −3.4 [−11.8, +4.7] | **−4.8 m [−7.2, −1.7]** |
| boosting − best CNN | +1.6 [−5.7, +8.4] | −3.4 [−11.7, +4.5] | **−3.1 m [−6.5, −0.8]** |

What this says:
1. **Calibration only matters if the absolute level is kept** (§22). With the chip median removed it changes
   nothing; with absolute σ0 every score improves, and the paired intervals exclude 0. The physical
   brightness of a ship is real information that the old normalisation threw away.
2. **VH and the measured size add nothing measurable on top** for the CNN. VH helps tankers (recall 31% → 49%)
   but costs passenger ships; overall the difference is within noise.
3. **Class weights trade plain accuracy for balanced accuracy.** Without them the network answers "Cargo" more often:
   62.5% accuracy, but the rare classes suffer (balanced −8 points). Keep them, since the goal is to recognise every type.
4. **Augmentation mainly helps the length.** Without rotations/mirrors the length error grows by 3 m.
5. **Nine hand-made numbers do as well as the CNN on class, and better on length.** A forest gets 11.6 m against the
   CNN's 16.4 m, and the interval excludes 0. With ~1000 ships, the CNN can't yet learn more than a few good measurements.
6. **The learning curve says the CNN is still data-hungry and the trees are not.** From 247 → 998 training ships
   the CNN goes from 45.7% → 51.7% balanced accuracy and from 28.1 → 16.4 m length error, still rising at the right edge.
   The forest and boosting are nearly flat (length 13.0 → 11.6 m). More images should help the CNN; for the trees,
   better *numbers* are needed instead.

Figures: [`figures/steps123_comparison.png`](figures/steps123_comparison.png),
[`figures/study_comparison.png`](figures/study_comparison.png),
[`figures/learning_curve.png`](figures/learning_curve.png) (descriptions in [`figures.md`](figures.md)).

## 30. Conformal prediction: answers with a guaranteed hit rate

A classifier that says "Cargo" is right 56% of the time, but it doesn't tell you *which* answers to trust.
Conformal prediction turns it into one that says "{Cargo, Tanker}" and is right (the truth is in the set)
for a chosen share of ships, say 90%, **whatever the model is**.

**Recipe.**
1. Keep n ships out of training (the calibration set, here 170 ships from 7 October dates).
2. For each, compute a **nonconformity score**: how surprised the model is by the truth, s = 1 − p(true class).
3. Sort the scores and take q̂ = the ⌈(n+1)(1−α)⌉-th smallest.
4. For a new ship, the set is every class k with 1 − p_k ≤ q̂.

**Why it works.** If the new ship and the n calibration ships are **exchangeable** (any order of the n + 1
ships is equally likely, e.g. all drawn the same way), the new ship's score is equally likely to land in any of the
n + 1 rank positions. So the chance it's above the ⌈(n+1)(1−α)⌉-th calibration score is at most α, and
the set contains the truth with probability at least 1 − α. The "+1" is that new ship's own slot; without it
coverage would be slightly too low for small n. Worked number: n = 170, α = 0.1 → ⌈171 · 0.9⌉ = 154th smallest.

**One threshold or one per class.** The guarantee is *on average over ships*. Since 54% of ships are Cargo,
the method can reach 90% overall while missing a rare class often. "Mondrian" conformal repeats the recipe
**within each true class** (only Passenger calibration ships set the Passenger threshold), so each class
gets its own 90%, at the price of bigger sets.

**Length intervals.** Same recipe with s = |log L̂ − log L|. The interval is [L̂ e^{−q̂}, L̂ e^{q̂}], a factor
e^{q̂} either way.

**Results (90% requested, 198 November test ships).**

| model | type coverage (one / per-class) | mean set size | single answers (right) | Passenger coverage (one / per-class) | length interval | length coverage |
|---|---|---|---|---|---|---|
| CNN (σ0 VV+VH, 5 seeds averaged) | 85.9% / 84.8% | 2.26 / 2.68 | 12% (78%) | 36% / 68% | ×/÷ 1.73 | 96.0% |
| random forest | 84.8% / 87.4% | 2.02 / 2.64 | 19% (68%) | 36% / 86% | ×/÷ 1.49 | 93.9% |
| gradient boosting | 89.4% / 90.4% | 2.41 / 2.82 | 12% (87%) | 36% / 91% | ×/÷ 1.59 | 95.5% |

How to read it:
1. **The guarantee roughly holds but slips a little for the CNN and forest** (85–87% for 90% requested). The standard error with
   198 ships is √(0.9·0.1/198) ≈ 2.1%, so 86% is about 2 s.e. low. The likely reason is a broken assumption: the
   calibration ships are from October and the test ships from November, so they're not perfectly exchangeable
   (weather, season, traffic). Lengths go the other way (94–96%), so the November ships' lengths were easier.
2. **The sets are big: about 2–3 of the 4 types.** That's the honest answer: to be 90% sure, the model usually has to name
   two types. Only ~12% of ships get a single answer, but those are right 78–87% of the time: the model *knows* when it's sure.
3. **One threshold fails the rare class**: Passenger ships are covered only 36% of the time. Per-class thresholds fix that
   (68–91%) for half a type more per set.
4. **Length: about ×/÷ 1.5–1.7 at 90%**, e.g. a ship predicted at 150 m is between 100 and 225 m (forest: 101–224 m).

Figures: [`figures/conformal_cnn.png`](figures/conformal_cnn.png), [`figures/conformal_boost.png`](figures/conformal_boost.png).

## 31. Transfer learning: starting from ImageNet

**Idea.** A network's first layers learn generic patterns (edges, blobs, textures); only the last layers are about
the task. If a network has already learnt those generic layers on a huge dataset, we can start from its weights and
**fine-tune** on our 828–998 ships, instead of learning everything from random numbers.

**The pretrained network.** ResNet-18, trained on ImageNet: 1.28 million colour photos, 1000 everyday categories
(about a dozen of them are boats, all optical side views). It has never seen a radar image, a Sentinel-1 scene or any of
our ships or dates, so nothing about our test set can leak in. The weights only set the **starting point**. Training
data, test ships and scoring are exactly as before, and the settings (30 epochs, learning rates) were fixed in advance.

**The fair control.** ResNet-18 has 11.7 million weights against our ShipNet's ~73 thousand. To separate "bigger network"
from "pretraining" we also train the **same ResNet-18 from random weights**.

**Residual connections (why ResNet trains well).** Each block computes y = x + F(x): it learns a *correction* F to
its input instead of a whole new representation. Gradients flow straight through the "+ x", so even deep networks keep learning.

**Results (same 198 November test ships, 5 seeds each):**

| run | accuracy | balanced accuracy | median length error |
|---|---|---|---|
| ShipNet, σ0 VV+VH (our best small CNN) | 56.0 ± 2.6% | 51.7 ± 1.5% | 16.4 ± 1.6 m |
| ResNet-18 from random weights | 58.2 ± 1.3% | 50.7 ± 1.8% | **10.3 ± 0.8 m** |
| ResNet-18 from ImageNet (transfer) | 60.7 ± 2.9% | 52.1 ± 3.0% | 17.6 ± 1.1 m |
| random forest, 9 numbers | 56.8 ± 0.6% | 48.2 ± 0.4% | 11.6 ± 0.1 m |

Paired differences (§26): ImageNet − scratch: accuracy +2.5 [−1.9, +7.2], balanced +1.4 [−3.3, +6.3],
length **+7.4 m [+5.1, +9.3]** (worse). Scratch ResNet − ShipNet: length **−6.1 m [−7.9, −3.8]**.

What this says:
1. **Pretraining on photos doesn't help with ship type** (differences within noise) and **hurts length** by 7 m.
   Photo features (colour, texture, object outlines under daylight) don't match radar speckle and bright point scatterers;
   the network spends its training unlearning them. Transfer works best when the source images resemble the target ones,
   which is why SAR ship datasets (xView3, OpenSARShip) would be the better source.
2. **The bigger network itself helps length**: ResNet-18 from scratch reaches 10.3 m, the best so far (the forest has 11.6 m).
   Its classes are no better than the small CNN's.
3. Ship type stays stuck near 50% balanced accuracy for every model: CNNs, trees, pretrained or not. The limit seems to be
   the information in a 10 m-resolution chip, not the model.

## 32. Dark vessels: what is left when AIS explains nothing

**The question.** 1135 moving detections over 46 images have no AIS partner. A dark ship (AIS off, broken, or not
required) is one possibility; others are look-alikes. We rule those out one by one, then check how many *real* ships
the checks would wrongly throw away.

**Azimuth ambiguities ("ghosts").** The radar samples each target's Doppler history at the pulse rate PRF (≈ 1450–1720 Hz,
one value per sub-swath). Sampling folds frequencies: energy at Doppler f also appears at f ± PRF. The processor maps
Doppler to along-track time with the FM rate K_a (§17): a Doppler offset of PRF moves the echo by PRF / |K_a| seconds,
i.e. along the ground by

$$\Delta_{amb} = v_g \frac{\text{PRF}}{|K_a|} \approx \frac{\lambda R\,\text{PRF}\,v_g}{2 V^2}$$

With v_g ≈ 6.7 km/s, PRF ≈ 1700 Hz and |K_a| ≈ 2300 Hz/s, that's about 5 km. Our 46 images give 4.4–5.6 km
(median 5.2 km). The ghost is 20–30 dB fainter than its parent, so only very bright ships leave visible ones.

**The data confirm it.** For every faint unpaired detection we measured its offset from every ≥ 10 dB brighter detection
within 9 km, in the satellite's frame. Pairs within 300 m across track pile up at **±4.75 km along track** (figure
`dark_ambiguity_offsets.png`), right on a predicted distance. Elsewhere the counts are flat.

**The checks and how often they fire.**

| reason (first that applies) | unpaired detections | share of real AIS ships it would wrongly remove |
|---|---|---|
| weak (< 8 pixels) | 265 | 3.6% |
| AIS ship within 1.5 km, not paired | 122 | 13.8% |
| fragment of a brighter ship within 300 m | 120 | 2.2% |
| azimuth ambiguity | 68 | 0.3% |
| image edge (< 1 km) | 16 | 0.2% |
| **dark candidate** | **544** | — |

**Injection test (recall).** We ran the same checks on the 1214 AIS-paired moving ships, as if their AIS were missing.
82.4% survive. So the checks keep about 4 of 5 real ships; the "AIS nearby" check costs the most (busy lanes). If every
candidate were real, the true number of dark ships would be about 544 / 0.824 ≈ 660. That's an upper estimate, because
the checks' **precision** (how many candidates are clutter) can't be measured without ground truth.

**What the candidates look like.** About 8.5 per image (median). Median measured length 54 m against 143 m for AIS ships
(the measurement overestimates small objects, §24, so the true sizes are smaller). The forest calls 89% of them "Other" (small
craft), and 48% sit within 1.5 km of land (AIS ships: 32%), with clusters off harbours and marinas. Most "dark" objects
are therefore small boats that aren't required to carry AIS (fishing boats under 15 m, pleasure craft), plus some
near-shore clutter. Only 36% get a single-type answer at 90% confidence: these are uncertain calls.

## 33. Self-supervised pretraining (SimCLR)

**Idea.** Learn good features from images **without labels**, then fine-tune on the few labelled ships. The labels come
from the data itself: two random alterations ("views") of the same chip should be recognised as the same thing.

**The views** (code-explained §41) change what doesn't matter for "which object is this": position (random 64 px crop of
an 80 px chip), orientation (rotation, mirror), overall level (±3 dB per layer) and speckle (fresh Gamma(4, 1/4) noise,
mean 1, spread 50%). What survives all of them (length, shape, the bright scatterers, the VH/VV contrast) is what the network learns.

**The loss (NT-Xent).** A batch of N chips gives 2N views, each mapped to a unit vector z. For view i with partner j:

$$\ell_i = -\log \frac{\exp(z_i\cdot z_j/\tau)}{\sum_{k\neq i}\exp(z_i\cdot z_k/\tau)}$$

It's a cross-entropy (§17) where the "classes" are the 2N − 1 other views and the right answer is the partner. z·z is the
cosine similarity (−1 to 1); the temperature τ = 0.2 sharpens it. Random vectors would give ℓ ≈ ln(2N − 1) = ln 511 = 6.24
for N = 256: that's the dashed line in the loss figure. We reached 2.51: the partner gets on average e^{−2.51} ≈ 8% of the
probability among 511 candidates, 40 times more than chance.

**Why a projection head.** The loss is computed on a 128-number projection of the 512 backbone features, and the head is thrown
away afterwards. The head can discard information the game doesn't need (e.g. brightness level, which the views randomise) while the
backbone keeps it, and that information can matter for the real task (absolute σ0 did, §29).

**No leakage.** Unlabelled chips come only from the 30 training dates (3180 chips: 1696 moving detections, 298 fixed objects,
1186 open-sea spots). The pretraining never sees a test or calibration date or any label. The fine-tuning is exactly the ImageNet
run's (§31): same 998 ships, 30 epochs, learning rates fixed in advance.

**Results (198 November test ships, 5 seeds):**

| run | accuracy | balanced accuracy | median length error |
|---|---|---|---|
| ResNet-18 from random weights | 58.2 ± 1.3% | 50.7 ± 1.8% | 10.3 ± 0.8 m |
| ResNet-18 from ImageNet | 60.7 ± 2.9% | 52.1 ± 3.0% | 17.6 ± 1.1 m |
| **ResNet-18 self-supervised on our chips** | **61.4 ± 1.2%** | **55.3 ± 1.3%** | **9.7 ± 0.7 m** |

Paired, self-supervised − scratch: accuracy +3.2 [−1.8, +8.0], balanced **+4.5 [−0.2, +9.5]** (better in 97% of resamples),
length −0.6 m [−2.2, +0.7]. It's the best model so far on all three scores, and the first to clearly lift balanced accuracy above the
~50% where every other model stopped. The interval only just touches 0, and this is one comparison among many (§26), so treat it as
promising, to be confirmed with the bigger dataset. Pretraining on **radar** chips helps where pretraining on **photos** didn't.

## 34. Precision, recall, F1 and AP: every metric, for both stages

The project has two stages, and each gets its own scores.

### Classifier (ship type)

For type k, count over the test ships: TP_k (is k, called k), FP_k (called k, is not), FN_k (is k, called something else).

- precision_k = TP_k / (TP_k + FP_k): "when the model says Tanker, how often is it right?"
- recall_k = TP_k / (TP_k + FN_k): "of the real tankers, how many did it find?" (the diagonal of the row-normalised confusion matrix)
- F1_k = 2·P·R / (P + R): the harmonic mean, high only when both are high.
- **macro-F1** = mean of F1_k over the 4 types (each type counts once, like balanced accuracy = mean of recall_k).
- **accuracy** = Σ TP_k / N (each ship counts once, so dominated by Cargo).

Every run now reports all of them (`scores_of` adds macro-F1; `scripts/class_report.py` gives the per-class table from saved predictions).
Test set, 198 ships, 5-seed mean ± seed sd [95% bootstrap interval]:

| run | accuracy % | balanced accuracy % | macro-F1 |
|---|---|---|---|
| small CNN (s0_vvvh_abs) | 56.0 ± 2.6 [49.8, 61.9] | 51.7 ± 1.5 [45.1, 58.5] | 0.502 [0.439, 0.564] |
| ResNet-18 from scratch | 58.2 ± 1.3 [52.4, 63.9] | 50.7 ± 1.8 [44.3, 57.3] | 0.498 [0.434, 0.560] |
| ResNet-18 ImageNet | 60.7 ± 2.9 [55.7, 66.2] | 52.1 ± 3.0 [45.8, 58.5] | 0.516 [0.447, 0.578] |
| **ResNet-18 self-supervised** | **61.4 ± 1.2 [55.1, 67.7]** | **55.3 ± 1.3 [48.2, 62.5]** | **0.536 [0.464, 0.606]** |
| random forest | 56.8 ± 0.6 [49.8, 63.5] | 48.2 ± 0.4 [40.4, 56.2] | 0.477 [0.393, 0.556] |
| CNN without class weights | 62.5 ± 0.7 [56.0, 68.9] | 43.5 ± 1.0 [37.9, 49.5] | 0.414 [0.350, 0.478] |

Per class, precision / recall / F1 (%, %, 0–1), test ships in brackets:

| run | Cargo (106) | Tanker (39) | Passenger (22) | Other (31) |
|---|---|---|---|---|
| ResNet-18 self-supervised | 81.6 / 65.8 / 0.73 | 41.5 / 71.3 / 0.52 | 32.9 / 22.7 / 0.27 | 63.8 / 61.3 / 0.63 |
| CNN without class weights | 63.1 / 95.3 / 0.76 | 0.0 / 0.0 / 0.00 | 35.3 / 17.3 / 0.23 | 73.1 / 61.3 / 0.67 |

The unweighted model has the highest accuracy and the lowest macro-F1: accuracy rewards the lazy answer, macro-F1 punishes it.
Tankers: the best model finds 71% of them but only 42% of its "Tanker" calls are right (many are Cargo or Passenger ships), which is the
price of class weights (§17): they buy recall on rare types with precision.

### Detector (is there a ship?)

Truth = AIS ships on open sea at image time; TP = detection paired with AIS, FP = moving detection without AIS, FN = open-sea AIS ship
with no detection. A dark vessel counts as FP, so **precision is a lower bound**.

**Precision–recall curve and AP.** Each detection has a score (its peak brightness, dB). Sort detections by score; keeping the top n gives
precision P_n and recall R_n. AP = Σ_n (R_n − R_{n−1}) P_n, the area under the curve. Some AIS ships are never detected, so recall stops at
R_max < 1 and AP ≤ R_max. (mAP, "mean AP", averages AP over classes and IoU thresholds for box detectors; with one class, "ship", and a
distance gate instead of IoU, AP is the right number.)

| images | TP | FP | FN | precision | recall | F1 | AP |
|---|---|---|---|---|---|---|---|
| all 46 | 1214 | 1135 | 716 | 51.7% | 62.9% | 0.57 | 0.56 |
| 9 test dates (November) | 200 | 134 | 33 | 59.9% | 85.8% | 0.71 | 0.77 |

Recall by AIS length, all images: < 25 m 23% (714 ships), 25–50 m 63%, 50–100 m 94%, 100–200 m 95%, > 200 m 94%. The detector finds
almost every ship over 50 m; the missed ones are small boats near the 20 m resolution limit. That's also why November scores higher:
fewer leisure boats in winter.

## 35. Validation, not test (evaluation protocol v1)

Every score in §19–§34 was computed on the 9 November dates, which were then used to choose between 20+ models. Choosing the
best of N on one set biases its score upwards (for N = 10–25 equally good models by up to 1.5–2 bootstrap standard errors,
5–7 points; less here because the models' errors are correlated). So those dates are now the **validation set** and those numbers
are **validation** results. The real test is sealed by `configs/splits.toml` and `docs/evaluation-protocol.md`: the even months of
the Nov 2025–Jul 2026 images and the Great Belt, scored once after the models are frozen.

**Vessel overlap** (`scripts/split_report.py`): 30% of validation chips (45 of 155 vessels) are ships also in training, from 24%
for Cargo to 52% for Other. On the validation set the self-supervised model scores macro-F1 0.50 on new vessels (139 chips) and
0.56 on seen ones (59 chips); the forest 0.47 and 0.45. No large memorisation gap, but the sealed test's headline will use new
vessels only.

## 36. The full metric suite (experiment plan v2)

- **MCC** (Matthews correlation): with C the confusion matrix, t_k true counts, p_k predicted counts, c = Σ C_kk, s = N:
  MCC = (c·s − Σ t_k p_k) / √((s² − Σ p_k²)(s² − Σ t_k²)). 0 for chance or a constant answer, 1 when perfect.
- **Cohen's κ** = (p_o − p_e)/(1 − p_e): observed agreement p_o against the agreement p_e = Σ_k P(true k)·P(pred k) expected by chance.
- **log-loss** = −mean ln p(true class); **Brier** = mean Σ_k (p_k − 1[y = k])²; both judge the probabilities, not just the top pick.
- **ECE** (expected calibration error) = Σ_bins (n_b/N)·|accuracy_b − mean confidence_b| over 15 confidence bins.
- **Length:** besides the median absolute error, MAE, RMSE, bias (mean signed error: negative = lengths underestimated),
  **MdAPE** = median |error| / true length (a 10 m miss matters more on a 30 m boat), R² = 1 − Σe²/Σ(L − L̄)².
- **Cluster bootstrap:** resample whole dates, not ships (`cluster_draw`), because ships of one date share wind, sea and orbit.
  With only 9 validation dates these intervals are wide and may cover slightly less than 95%.
- **McNemar (exact):** on ships where exactly one of two models is right, b = "A right, B wrong", c = the reverse; under "equally
  good" b ~ Binomial(b + c, ½). Applied to each model's majority vote over seeds.
- **Benjamini–Hochberg at q = 10%:** sort the m p-values; reject the k smallest, where k is the largest i with p_(i) ≤ q·i/m. It
  controls the expected share of false discoveries among the claimed differences.
- **Grouped cross-validation for tuning:** the training dates are split into 3 folds of whole dates; each hyperparameter trial
  trains on 2 folds and is scored on the third, 3 times. Validation dates never take part, so validation scores stay usable for
  comparing model families.

## 37. Class weights and stated probabilities: the prior correction

Training with class weights w_k = N/(K n_k) is equivalent to training on a data set where every class is equally common. The model's
probabilities then estimate p_bal(k | x) ∝ w_k·p(k | x) (Bayes' rule with flat priors instead of the real ones), so rare classes are
over-stated: the self-supervised ResNet gives Tanker 33% on average on validation, where 20% of the ships are tankers. Undoing it:
p(k | x) = (p_bal(k | x)/w_k) / Σ_j (p_bal(j | x)/w_j). The top choice may change (towards common classes), so balanced accuracy
uses the uncorrected argmax; the correction is for the stated probabilities (log-loss, Brier, ECE, conformal sets).

On the November validation ships (date-cluster bootstrap), for the old self-supervised ResNet: log-loss 0.98 → 0.99, Brier
0.53 → 0.50, ECE 8.5% → 8.9%. For the networks the correction barely helps (unlike the linear model, where it restores the
unweighted values), because their error is over-confidence on whichever class they pick rather than a shifted prior; temperature
scaling, planned in v2, addresses that. Both are reported.

## 38. Label smoothing

With K classes and smoothing ε, the target for a ship of class y is q_k = (1 − ε)·[k = y] + ε/K. The loss is the cross-entropy
−Σ_k q_k log p_k. With ε = 0.1 and K = 4, the true class gets 0.925 and each other class 0.025. If a label is wrong, the model is
no longer pushed to put probability 1 on it (log p → −∞ would cost unboundedly); the largest gain from fitting it is capped, which
limits how much a few mislabelled ships can bend the decision boundary. It also stops probabilities from going to exactly 0 or 1,
which tends to lower log-loss and ECE.

## 39. Confident learning and temperature scaling

**Temperature scaling.** For logits z and T > 0, p_k(T) = exp(z_k/T) / Σ_j exp(z_j/T). T = 1 is the model; T > 1 flattens the
distribution (less confident), T < 1 sharpens it. argmax_k z_k/T = argmax_k z_k, so accuracy and F1 are unchanged. T is the one
parameter that minimises −Σ log p_{y_i}(T) on held-out (calibration) ships. Since the model's output is log p plus a constant
per ship, log p can stand in for z.

**Confident learning.** With out-of-sample probabilities p_i, the self-confidence threshold of class k is
t_k = mean of p_{ik} over ships labelled k. Ship i labelled y_i is "confidently another class" if p_{iy_i} < t_{y_i} and p_{ik} ≥ t_k
for some k ≠ y_i. Per-class thresholds matter because rare classes get lower probabilities overall. The flags depend on the
model: a weak model flags many correct labels, so the flag rate is an upper bound on noise until the manual audit measures it.

**Label error rate from the audit.** If e of the n = 100 random chips are wrong, the Clopper-Pearson 95% interval for the error rate
is [B(0.025; e, n − e + 1), B(0.975; e + 1, n − e)], with B the Beta quantile function.
