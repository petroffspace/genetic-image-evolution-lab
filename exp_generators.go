package main

import (
	"math"
	"math/rand"
)

// ============================================================================
// EXPERIMENTAL GENERATIVE ALGORITHMS (R1–R5, RenderVersion >= 8)
// ============================================================================

// downsamplePeriodic maps an n×n periodic field down to m×m using exact
// block averaging when n is a multiple of m and bilinear periodic sampling
// otherwise.
func downsamplePeriodic(src []float64, n, m int) []float64 {
	out := make([]float64, m*m)
	if n == m {
		copy(out, src[:m*m])
		return out
	}
	if n > m && n%m == 0 {
		k := n / m
		inv := 1.0 / float64(k*k)
		parallelRows(m, func(ya, yb int) {
			for y := ya; y < yb; y++ {
				for x := 0; x < m; x++ {
					var s float64
					for dy := 0; dy < k; dy++ {
						row := (y*k + dy) * n
						for dx := 0; dx < k; dx++ {
							s += src[row+x*k+dx]
						}
					}
					out[y*m+x] = s * inv
				}
			}
		})
		return out
	}
	toN := float64(n) / float64(m)
	parallelRows(m, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			sy := (float64(y)+0.5)*toN - 0.5
			for x := 0; x < m; x++ {
				sx := (float64(x)+0.5)*toN - 0.5
				out[y*m+x] = samplePeriodic(src, n, sx, sy)
			}
		}
	})
	return out
}

func catmullRom4(p0, p1, p2, p3, t float64) float64 {
	t2 := t * t
	t3 := t2 * t
	return 0.5 * ((2 * p1) +
		(-p0+p2)*t +
		(2*p0-5*p1+4*p2-p3)*t2 +
		(-p0+3*p1-3*p2+p3)*t3)
}

// upsamplePeriodicCubic reconstructs an n×n periodic field from an m×m grid
// (power-of-two m) via separable Catmull-Rom interpolation so downstream 2.5D
// PBR normals remain C^1-smooth without bilinear faceting.
func upsamplePeriodicCubic(src []float64, m, n int) []float64 {
	out := make([]float64, n*n)
	if n == m {
		copy(out, src[:n*n])
		return out
	}
	mask := m - 1
	if m&(mask) != 0 {
		sc := float64(m) / float64(n)
		parallelRows(n, func(ya, yb int) {
			for y := ya; y < yb; y++ {
				for x := 0; x < n; x++ {
					out[y*n+x] = samplePeriodicNonPow2(src, m, (float64(x)+0.5)*sc-0.5, (float64(y)+0.5)*sc-0.5)
				}
			}
		})
		return out
	}
	sc := float64(m) / float64(n)
	parallelRows(n, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			fy := (float64(y)+0.5)*sc - 0.5
			iy := int(math.Floor(fy))
			ty := fy - float64(iy)
			y0, y1, y2, y3 := (iy-1)&mask, iy&mask, (iy+1)&mask, (iy+2)&mask
			for x := 0; x < n; x++ {
				fx := (float64(x)+0.5)*sc - 0.5
				ix := int(math.Floor(fx))
				tx := fx - float64(ix)
				x0, x1, x2, x3 := (ix-1)&mask, ix&mask, (ix+1)&mask, (ix+2)&mask
				r0 := catmullRom4(src[y0*m+x0], src[y0*m+x1], src[y0*m+x2], src[y0*m+x3], tx)
				r1 := catmullRom4(src[y1*m+x0], src[y1*m+x1], src[y1*m+x2], src[y1*m+x3], tx)
				r2 := catmullRom4(src[y2*m+x0], src[y2*m+x1], src[y2*m+x2], src[y2*m+x3], tx)
				r3 := catmullRom4(src[y3*m+x0], src[y3*m+x1], src[y3*m+x2], src[y3*m+x3], tx)
				out[y*n+x] = catmullRom4(r0, r1, r2, r3, ty)
			}
		}
	})
	return out
}

func samplePeriodicNonPow2(f []float64, n int, x, y float64) float64 {
	fx, fy := math.Floor(x), math.Floor(y)
	ix, iy := int(fx), int(fy)
	tx, ty := x-fx, y-fy
	mod := func(v int) int {
		v %= n
		if v < 0 {
			v += n
		}
		return v
	}
	x0, y0 := mod(ix), mod(iy)
	x1, y1 := mod(ix+1), mod(iy+1)
	top := f[y0*n+x0]*(1-tx) + f[y0*n+x1]*tx
	bot := f[y1*n+x0]*(1-tx) + f[y1*n+x1]*tx
	return top*(1-ty) + bot*ty
}

// ============================================================================
// R1: HYDRAULIC & THERMAL EROSION + SEDIMENTATION
// ============================================================================

// applyErosion simulates resolution-invariant periodic shallow-water hydraulic
// erosion and thermal talus slumping on a 256×256 tile sub-grid, carving
// dendritic river canyons and depositional fans before blending back into base.
func applyErosion(base []float64, n int, cfg Genome) {
	if cfg.RenderVersion < 8 || cfg.Erosion.Mode <= 0 || cfg.Erosion.Mix <= 0.001 {
		return
	}
	const m = 256
	const mask = m - 1

	h0 := downsamplePeriodic(base, n, m)
	standardize(h0)

	h := make([]float64, m*m)
	hInit := make([]float64, m*m)
	for i, v := range h0 {
		hv := v * 0.25
		h[i], hInit[i] = hv, hv
	}

	water := make([]float64, m*m)
	waterNext := make([]float64, m*m)
	sed := make([]float64, m*m)
	sedNext := make([]float64, m*m)
	dh := make([]float64, m*m)
	for i := range water {
		water[i] = 1.0
	}

	steps := clampi(cfg.Erosion.Steps, 6, 24)
	strength := clampF(cfg.Erosion.Strength, 0.15, 1.0)
	talusWeight := clampF(cfg.Erosion.Talus, 0, 1.0)
	if cfg.Erosion.Mode == 1 {
		talusWeight *= 0.25
	}
	talusThresh := 0.05 + 0.14*(1.0-talusWeight)

	// 8 periodic neighbor offsets with inverse-distance weights.
	dx := [8]int{1, -1, 0, 0, 1, -1, 1, -1}
	dy := [8]int{0, 0, 1, -1, 1, 1, -1, -1}
	const invDiag = 1.0 / math.Sqrt2
	invDist := [8]float64{1, 1, 1, 1, invDiag, invDiag, invDiag, invDiag}

	for step := 0; step < steps; step++ {
		for i := range waterNext {
			waterNext[i] = 0.22 // steady uniform rainfall
			sedNext[i] = 0
			dh[i] = 0
		}

		// 1. Outflow routing & stream-power erosion/deposition.
		for y := 0; y < m; y++ {
			for x := 0; x < m; x++ {
				p := y*m + x
				hp := h[p]
				var drops [8]float64
				var sumDrop, maxSlope float64
				var gx, gy float64
				xp, xm := (x+1)&mask, (x-1)&mask
				yp, ym := (y+1)&mask, (y-1)&mask
				gx = (h[y*m+xp] - h[y*m+xm]) * 0.5 * 8.0
				gy = (h[yp*m+x] - h[ym*m+x]) * 0.5 * 8.0
				grad := math.Hypot(gx, gy)

				for k := 0; k < 8; k++ {
					nx, ny := (x+dx[k])&mask, (y+dy[k])&mask
					d := (hp - h[ny*m+nx]) * invDist[k]
					if d > 0 {
						drops[k] = d
						sumDrop += d
						if d > maxSlope {
							maxSlope = d
						}
					}
				}

				if sumDrop > 1e-10 {
					flowOut := 0.78 * water[p]
					cap := strength * 0.055 * math.Pow(clampF(water[p], 0.05, 10.0), 0.65) * (0.06 + math.Tanh(1.6*grad))
					if sed[p] < cap {
						erode := math.Min(0.032, 0.38*(cap-sed[p]))
						dh[p] -= erode
						sed[p] += erode
					} else {
						dep := math.Min(sed[p], 0.28*(sed[p]-cap))
						dh[p] += dep
						sed[p] -= dep
					}
					sedOut := 0.72 * sed[p]
					sedNext[p] += sed[p] - sedOut
					invSum := 1.0 / sumDrop
					for k := 0; k < 8; k++ {
						if drops[k] <= 0 {
							continue
						}
						wFrac := drops[k] * invSum
						nx, ny := (x+dx[k])&mask, (y+dy[k])&mask
						q := ny*m + nx
						waterNext[q] += flowOut * wFrac
						sedNext[q] += sedOut * wFrac
					}
				} else {
					// Pit/basin: deposit suspended sediment gently.
					dep := 0.35 * sed[p]
					dh[p] += dep
					sedNext[p] += sed[p] - dep
					waterNext[p] += 0.45 * water[p]
				}

				// Thermal talus slumping on over-steep cliffs.
				if talusWeight > 0.02 && maxSlope > talusThresh {
					var slumpSum float64
					for k := 0; k < 8; k++ {
						if drops[k] > talusThresh {
							slumpSum += drops[k] - talusThresh
						}
					}
					if slumpSum > 1e-10 {
						amt := math.Min(0.04, 0.22*talusWeight*(maxSlope-talusThresh))
						dh[p] -= amt
						invS := amt / slumpSum
						for k := 0; k < 8; k++ {
							if drops[k] > talusThresh {
								nx, ny := (x+dx[k])&mask, (y+dy[k])&mask
								dh[ny*m+nx] += (drops[k] - talusThresh) * invS
							}
						}
					}
				}
			}
		}

		for i := range h {
			h[i] += dh[i]
			water[i] = clampF(waterNext[i], 0.05, 16.0)
			sed[i] = clampF(sedNext[i], 0, 2.0)
		}
	}

	eroded := make([]float64, m*m)
	for i := range eroded {
		eroded[i] = (h[i] - hInit[i]) + 0.65*h[i]
	}
	standardize(eroded)
	eroded = boxBlurPeriodicFrac(eroded, m, 0.75)
	out := upsamplePeriodicCubic(eroded, m, n)
	standardize(out)
	standardize(base)
	mix := clampF(cfg.Erosion.Mix*strength, 0, 0.92)
	for i := range base {
		base[i] = base[i]*(1-mix) + out[i]*mix
	}
}

// ============================================================================
// R2: VOLUMETRIC CLOUD / NEBULA RAYMARCHER
// ============================================================================

func henyeyGreenstein(g, cosTheta float64) float64 {
	g2 := g * g
	denom := math.Max(1e-3, 1.0+g2-2.0*g*cosTheta)
	return (1.0 - g2) / (4.0 * math.Pi * denom * math.Sqrt(denom))
}

// applyVolumetric treats the structure tile as a 3D slab cloud/nebula volume,
// marching view & shadow rays with Beer-Lambert extinction and Henyey-Greenstein
// forward silver-lining scattering on a periodic 256×256 grid.
func applyVolumetric(base []float64, n int, cfg Genome) {
	if cfg.RenderVersion < 8 || cfg.Vol.Mode <= 0 || cfg.Vol.Mix <= 0.001 {
		return
	}
	const m = 256
	const mask = m - 1

	d0 := downsamplePeriodic(base, n, m)
	standardize(d0)
	detail := synthChannel(m, m, rand.New(rand.NewSource(cfg.Seed^0xB0117E01)), Genome{
		Seed:          cfg.Seed ^ 0xB0117E01,
		Exponent:      2.5,
		BandLimit:     0.25,
		AxisStretch:   1.0,
		ConeWidth:     1.0,
		RenderVersion: cfg.RenderVersion,
		motionFlow:    cfg.motionFlow,
		motionMorph:   cfg.motionMorph,
		motionTau:     cfg.motionTau,
		motionPeriod:  cfg.motionPeriod,
	})
	standardize(detail)

	theta := cfg.ReliefAngle
	elev := clampF(cfg.Vol.SunElev+cfg.sunElevOff, 0.14, 1.30)
	lx := math.Cos(theta) * math.Cos(elev)
	ly := math.Sin(theta) * math.Cos(elev)
	lz := math.Sin(elev)

	densityMult := clampF(cfg.Vol.Density, 0.3, 3.0)
	anis := clampF(cfg.Vol.Anisotropy, 0.1, 0.85)
	steps := clampi(cfg.Vol.Steps, 4, 12)
	mode := cfg.Vol.Mode

	sampleDens := func(u, v, z float64) float64 {
		// Vertical slab envelope peaks near mid-cloud altitude z=0.52.
		zOff := (z - 0.52) / 0.44
		vEnv := math.Max(0, 1.0-zOff*zOff)
		f0 := samplePeriodic(d0, m, u, v)
		// Subtle altitude shear creates billowing overhang silhouettes.
		df := samplePeriodic(detail, m, u+z*14.0, v-z*10.0)
		if mode == 2 {
			// Nebula filaments + dark foreground dust lanes.
			core := smoothStepRange(-0.85, 1.35, 0.72*f0+0.34*df) * vEnv
			return core * densityMult * 1.15
		}
		// Cumulus deck: puffed flat cloud bases and fluffy tops.
		raw := 0.76*f0 + 0.28*df - 0.20*(1.0-z) + 0.12
		return math.Max(0, smoothStepRange(-0.35, 1.45, raw)*vEnv) * densityMult
	}

	out := make([]float64, m*m)
	const sunTaps = 4
	shadowScale := 26.0 * (float64(m) / 256.0)
	ds := 1.0 / float64(steps)

	parallelRows(m, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			ym := (y - 1) & mask
			yp := (y + 1) & mask
			for x := 0; x < m; x++ {
				xm := (x - 1) & mask
				xp := (x + 1) & mask
				gx := (d0[y*m+xp] - d0[y*m+xm]) * 0.5
				gy := (d0[yp*m+x] - d0[ym*m+x]) * 0.5
				gDotL := clampF((gx*lx+gy*ly)*0.6+lz*0.45, -0.92, 0.92)
				phase := 0.45 + 1.8*henyeyGreenstein(anis, gDotL)

				T := 1.0
				var lightAcc float64
				u0, v0 := float64(x), float64(y)
				for s := 0; s < steps; s++ {
					z := 0.90 - (float64(s)+0.5)*0.80*ds
					rho := sampleDens(u0, v0, z)
					if rho < 0.004 {
						continue
					}
					var tauSun float64
					for t := 1; t <= sunTaps; t++ {
						frac := float64(t) / float64(sunTaps)
						sz := z + frac*0.52*lz
						if sz > 1.0 {
							break
						}
						su := u0 + frac*shadowScale*lx
						sv := v0 + frac*shadowScale*ly
						tauSun += sampleDens(su, sv, sz) * 0.42
					}
					// Dual-scattering Beer-Powder energy produces bright silver linings
					// at intermediate optical thickness while shadowing dense cores.
					beer := math.Exp(-tauSun)
					powder := 1.0 - 0.65*math.Exp(-2.2*tauSun)
					sunEnergy := (0.65*beer + 0.35*math.Exp(-0.28*tauSun)) * powder * phase
					alpha := 1.0 - math.Exp(-rho*ds*1.6)
					lightAcc += T * alpha * sunEnergy
					T *= math.Exp(-rho * ds * 1.45)
					if T < 0.02 {
						break
					}
				}
				if mode == 2 {
					out[y*m+x] = lightAcc + 0.18*(1.0-T)*d0[y*m+x]
				} else {
					// Blend illuminated cloud body over crisp dark gaps.
					out[y*m+x] = lightAcc - 0.25*T
				}
			}
		}
	})

	standardize(out)
	out = boxBlurPeriodicFrac(out, m, 0.85)
	up := upsamplePeriodicCubic(out, m, n)
	standardize(up)
	standardize(base)
	mix := clampF(cfg.Vol.Mix, 0, 0.9)
	for i := range base {
		base[i] = base[i]*(1-mix) + up[i]*mix
	}
}

// ============================================================================
// R3: FFT MULTI-SCALE TURING MORPHOGENESIS
// ============================================================================

// applyTuring evolves nested multi-scale activator-inhibitor Difference-of-
// Gaussians patterns in periodic 256×256 FFT space for high-crispness biological
// skin, brain coral, lichen, and whorl morphologies.
func applyTuring(base []float64, n int, cfg Genome) {
	if cfg.RenderVersion < 8 || cfg.Turing.Mode <= 0 || cfg.Turing.Mix <= 0.001 {
		return
	}
	const m = 256
	u := downsamplePeriodic(base, n, m)
	standardize(u)

	scales := clampi(cfg.Turing.Scales, 2, 3)
	steps := clampi(cfg.Turing.Steps, 3, 10)
	baseFreq := clampF(cfg.Turing.Radius, 4.0, 18.0) // cycles/tile peak bandpass
	sharpen := clampF(cfg.Turing.Sharpen, 0.8, 2.4)
	aniso := cfg.Turing.Mode == 2
	cosA, sinA := math.Cos(cfg.SpecRot), math.Sin(cfg.SpecRot)

	// Build coarse and fine Difference-of-Gaussians spectral filters.
	coarseK := make([]float64, m*m)
	fineK := make([]float64, m*m)
	weights := [3]float64{0.46, 0.34, 0.20}
	for y := 0; y < m; y++ {
		fy := freqCoord(y, m)
		for x := 0; x < m; x++ {
			fx := freqCoord(x, m)
			rfx, rfy := fx, fy
			if aniso {
				uRot := fx*cosA + fy*sinA
				vRot := -fx*sinA + fy*cosA
				rfx, rfy = uRot, vRot*2.0
			}
			f2 := rfx*rfx + rfy*rfy
			// Peak DoG bandpass sits near f_peak; ratio between inhibitor and
			// activator Gaussian widths = 2.0 -> sigma_a^2 = 2/(3*f_p^2).
			fCoarse := baseFreq * 0.55
			saC := 1.0 / (math.Pi * fCoarse * fCoarse * 1.8)
			siC := saC * 4.0
			coarseK[y*m+x] = math.Exp(-f2*saC) - math.Exp(-f2*siC)

			var fFineVal float64
			for s := 1; s < scales; s++ {
				fs := baseFreq * math.Pow(1.75, float64(s-1))
				sa := 1.0 / (math.Pi * fs * fs * 1.8)
				si := sa * 4.0
				fFineVal += weights[s] * (math.Exp(-f2*sa) - math.Exp(-f2*si))
			}
			fineK[y*m+x] = fFineVal / 0.54
		}
	}

	buf := newComplexGrid(m, m)
	specC := newComplexGrid(m, m)
	specF := newComplexGrid(m, m)
	invN := 1.0 / float64(m*m)

	for st := 0; st < steps; st++ {
		for y := 0; y < m; y++ {
			for x := 0; x < m; x++ {
				buf[y][x] = complex(u[y*m+x], 0)
			}
		}
		fft2d(buf, false)
		for y := 0; y < m; y++ {
			for x := 0; x < m; x++ {
				b := buf[y][x]
				specC[y][x] = b * complex(coarseK[y*m+x]*invN, 0)
				specF[y][x] = b * complex(fineK[y*m+x]*invN, 0)
			}
		}
		fft2d(specC, true)
		fft2d(specF, true)
		for y := 0; y < m; y++ {
			for x := 0; x < m; x++ {
				dc := math.Tanh(2.2 * real(specC[y][x]))
				df := math.Tanh(2.2 * real(specF[y][x]))
				idx := y*m + x
				u[idx] = math.Tanh(sharpen * (u[idx] + 0.42*dc + 0.36*df))
			}
		}
		standardize(u)
	}

	up := upsamplePeriodicCubic(u, m, n)
	up = boxBlurPeriodicFrac(up, n, smoothBlurRadius(n, 0.90))
	standardize(up)
	standardize(base)
	mix := clampF(cfg.Turing.Mix, 0, 0.9)
	for i := range base {
		base[i] = base[i]*(1-mix) + up[i]*mix
	}
}

// ============================================================================
// R4: FRACTURE TESSELLATION & DENDRITIC CRYSTAL VENATION
// ============================================================================

// voronoiBisector evaluates periodic Voronoi nearest Euclidean distance d1,
// exact analytical bisector edge distance edgeDist (in normalized cell units),
// and nearest point's random hash cellVal.
func voronoiBisector(fx, fy float64, cells int, pts [][3]float64) (d1, edgeDist, cellVal float64) {
	gx := fx * float64(cells)
	gy := fy * float64(cells)
	ix := int(math.Floor(gx))
	iy := int(math.Floor(gy))
	d1Sq := math.Inf(1)
	d2Sq := math.Inf(1)
	var px1, py1, px2, py2 float64
	for dy := -1; dy <= 1; dy++ {
		ny := iy + dy
		wy := ((ny % cells) + cells) % cells
		for dx := -1; dx <= 1; dx++ {
			nx := ix + dx
			wx := ((nx % cells) + cells) % cells
			pt := pts[wy*cells+wx]
			px := float64(nx) + pt[0]
			py := float64(ny) + pt[1]
			rx, ry := gx-px, gy-py
			d2 := rx*rx + ry*ry
			if d2 < d1Sq {
				d2Sq = d1Sq
				px2, py2 = px1, py1
				d1Sq = d2
				px1, py1 = px, py
				cellVal = pt[2]
			} else if d2 < d2Sq {
				d2Sq = d2
				px2, py2 = px, py
			}
		}
	}
	d1 = math.Sqrt(d1Sq)
	mx, my := 0.5*(px1+px2), 0.5*(py1+py2)
	vx, vy := px2-px1, py2-py1
	norm := math.Hypot(vx, vy)
	if norm > 1e-8 {
		edgeDist = ((mx-gx)*vx + (my-gy)*vy) / norm
	} else {
		edgeDist = 0
	}
	if edgeDist < 0 {
		edgeDist = 0
	}
	return d1, edgeDist, cellVal
}

// applyFracture builds hierarchical porcelain/mud Voronoi cracks (Mode 1) or
// warped multi-octave dendritic crystal/mineral veins (Mode 2) cleanly across [0,n).
func applyFracture(base []float64, n int, cfg Genome) {
	if cfg.RenderVersion < 8 || cfg.Frac.Mode <= 0 || cfg.Frac.Mix <= 0.001 {
		return
	}
	c1 := clampi(int(math.Round(clampF(cfg.Frac.Density, 2.5, 14.0))), 2, 16)
	lip := clampF(cfg.Frac.Lip, 0.05, 0.9)
	width := clampF(cfg.Frac.Width, 0.04, 0.18)
	subdiv := clampF(cfg.Frac.Subdiv, 0, 0.95)
	mix := clampF(cfg.Frac.Mix, 0, 0.9)

	pts1 := cellPoints(cfg.phases().offset(13001), c1, 0.82)
	c2 := clampi(int(math.Round(float64(c1)*2.25)), c1+2, 32)
	pts2 := cellPoints(cfg.phases().offset(13507), c2, 0.85)
	if cfg.motionFlow > 0 {
		flowAmp := math.Min(0.45, 0.22*cfg.motionFlow) * 0.82
		seed1 := cfg.phases().offset(13001).seed
		seed2 := cfg.phases().offset(13507).seed
		orbitPts := func(pts [][3]float64, cells int, seed int64, jitter float64) {
			lo, hi := 0.5-jitter/2, 0.5+jitter/2
			for iy := 0; iy < cells; iy++ {
				for ix := 0; ix < cells; ix++ {
					ph := 2 * math.Pi * cellHash(seed, ix, iy, 17)
					ox := flowAmp * (math.Sin(2*math.Pi*cfg.motionTau+ph) - math.Sin(ph))
					oy := flowAmp * (math.Cos(2*math.Pi*cfg.motionTau+ph) - math.Cos(ph))
					idx := iy*cells + ix
					pts[idx][0] = reflectRange(pts[idx][0]+ox, lo, hi)
					pts[idx][1] = reflectRange(pts[idx][1]+oy, lo, hi)
				}
			}
		}
		orbitPts(pts1, c1, seed1, 0.82)
		orbitPts(pts2, c2, seed2, 0.85)
	}

	out := make([]float64, n*n)
	if cfg.Frac.Mode == 1 {
		// Hierarchical porcelain / dried mud cracks with concave saucer bowls and raised bevel lips.
		parallelRows(n, func(ya, yb int) {
			invN := 1.0 / float64(n)
			for y := ya; y < yb; y++ {
				fy := (float64(y) + 0.5) * invN
				for x := 0; x < n; x++ {
					fx := (float64(x) + 0.5) * invN
					d1, e1, val1 := voronoiBisector(fx, fy, c1, pts1)
					e := e1
					if val1 < subdiv {
						_, e2, _ := voronoiBisector(fx+0.13, fy+0.27, c2, pts2)
						eSub := e2 * 0.72
						if eSub < e {
							e = eSub
						}
					}
					fissure := -1.55 * (1.0 - smoothStepRange(0, width, e))
					lipBump := lip * math.Exp(-pow2Clamp((e-width*1.35)/(width*1.25)))
					bowl := 0.40 * lip * pow2Clamp(clampF(d1*1.35, 0, 1.4))
					out[y*n+x] = fissure + lipBump + bowl
				}
			}
		})
	} else {
		// Mode 2: Multi-octave warped dendritic crystal & frost veins.
		const wm = 256
		warpX := warpNoise(cfg.Seed^0xD3AD01, math.Max(2.0, 0.45*float64(c1)), wm)
		warpY := warpNoise(cfg.Seed^0xD3AD02, math.Max(2.0, 0.45*float64(c1)), wm)
		c3 := clampi(int(math.Round(float64(c1)*3.6)), c2+2, 48)
		pts3 := cellPoints(cfg.phases().offset(14111), c3, 0.90)
		parallelRows(n, func(ya, yb int) {
			invN := 1.0 / float64(n)
			for y := ya; y < yb; y++ {
				fy := (float64(y) + 0.5) * invN
				for x := 0; x < n; x++ {
					fx := (float64(x) + 0.5) * invN
					wx := samplePeriodic(warpX, wm, fx*wm, fy*wm) * 0.055 * (0.5 + subdiv)
					wy := samplePeriodic(warpY, wm, fx*wm, fy*wm) * 0.055 * (0.5 + subdiv)
					_, e1, _ := voronoiBisector(frac(fx+wx+2), frac(fy+wy+2), c1, pts1)
					_, e2, _ := voronoiBisector(frac(fx+1.3*wy+2.37), frac(fy-1.3*wx+2.71), c2, pts2)
					_, e3, _ := voronoiBisector(frac(fx-1.7*wx+3.19), frac(fy+1.7*wy+3.53), c3, pts3)
					v1 := 1.0 - smoothStepRange(0, width*1.15, e1)
					v2 := 1.0 - smoothStepRange(0, width*1.35, e2)
					v3 := 1.0 - smoothStepRange(0, width*1.65, e3)
					out[y*n+x] = 0.55*v1 + 0.32*(0.4+0.6*subdiv)*v2 + 0.22*lip*v3
				}
			}
		})
	}

	out = boxBlurPeriodicFrac(out, n, smoothBlurRadius(n, 1.35))
	standardize(out)
	standardize(base)
	for i := range base {
		base[i] = base[i]*(1-mix) + out[i]*mix
	}
}

// ============================================================================
// R5: PHYSICAL DISPERSION WAVE TANK & INTERFERENCE FIELDS
// ============================================================================

func waveDispersionTurns(freq, strength float64, period int) float64 {
	if strength <= 0 {
		return 0
	}
	k := math.Round(strength * 1.4 * math.Sqrt(math.Max(freq, 1.0)/4.0))
	if k < 1 {
		k = 1
	}
	if period >= 4 {
		maxK := float64(maxInt(1, period/6))
		if k > maxK {
			k = maxK
		}
	}
	return k
}

// applyWaveTank synthesizes coherent refracted circular emitters (Mode 1) or
// directional trochoidal gravity-capillary swell (Mode 2) with dispersive time
// cycling under motionFlow / motionWaves.
func applyWaveTank(base []float64, n int, cfg Genome) {
	if cfg.RenderVersion < 8 || cfg.Wave.Mode <= 0 || cfg.Wave.Mix <= 0.001 {
		return
	}
	wl := clampF(cfg.Wave.Wavelength, 2.0, 16.0)
	sharp := clampF(cfg.Wave.Sharpness, 0.05, 0.95)
	mix := clampF(cfg.Wave.Mix, 0, 0.9)
	wStr := math.Max(cfg.motionWaves, cfg.motionFlow*0.75)

	standardize(base)
	bath := boxBlurPeriodicFrac(base, n, math.Max(1.0, float64(n)/40.0))
	standardize(bath)

	out := make([]float64, n*n)
	if cfg.Wave.Mode == 1 {
		sources := clampi(cfg.Wave.Sources, 2, 5)
		type emitter struct{ x, y, freq, ph, kt float64 }
		em := make([]emitter, sources)
		freqMults := [5]float64{1.0, 1.32, 0.84, 1.56, 1.18}
		for s := 0; s < sources; s++ {
			f := wl * freqMults[s%5]
			em[s] = emitter{
				x:    cellHash(cfg.Seed^0x51A701, s, 1, 3),
				y:    cellHash(cfg.Seed^0x51A701, s, 2, 5),
				freq: f,
				ph:   2 * math.Pi * cellHash(cfg.Seed^0x51A701, s, 3, 7),
				kt:   waveDispersionTurns(f, wStr, cfg.motionPeriod),
			}
		}
		parallelRows(n, func(ya, yb int) {
			invN := 1.0 / float64(n)
			for y := ya; y < yb; y++ {
				fy := (float64(y) + 0.5) * invN
				for x := 0; x < n; x++ {
					fx := (float64(x) + 0.5) * invN
					eta := 0.16 * math.Tanh(0.7*bath[y*n+x])
					var sum float64
					for _, e := range em {
						dx := wrapMinDelta(fx - e.x)
						dy := wrapMinDelta(fy - e.y)
						r := math.Sqrt(dx*dx + dy*dy + 0.0006)
						phi := 2*math.Pi*(e.freq*r+eta-e.kt*cfg.motionTau) + e.ph
						atten := 1.0 / math.Sqrt(1.0+10.0*r*r)
						sum += math.Cos(phi) * atten
					}
					out[y*n+x] = sum
				}
			}
		})
	} else {
		// Mode 2: 12-component directional trochoidal gravity-capillary swell
		// restricted to integer periodic lattice wavevectors (kx, ky).
		const nComp = 12
		type comp struct{ kx, ky, amp, ph, kt float64 }
		comps := make([]comp, nComp)
		for k := 0; k < nComp; k++ {
			ang := cfg.SpecRot + (cellHash(cfg.Seed^0x77A1E, k, 1, 2)-0.5)*1.45
			sc := wl * (0.62 + 0.85*cellHash(cfg.Seed^0x77A1E, k, 3, 4))
			kx := math.Round(sc * math.Cos(ang))
			ky := math.Round(sc * math.Sin(ang))
			if kx == 0 && ky == 0 {
				kx = math.Max(2, math.Round(sc))
			}
			fMag := math.Hypot(kx, ky)
			comps[k] = comp{
				kx:  kx,
				ky:  ky,
				amp: math.Pow(wl/math.Max(fMag, 1.0), 0.75),
				ph:  2 * math.Pi * cellHash(cfg.Seed^0x77A1E, k, 5, 6),
				kt:  waveDispersionTurns(fMag, wStr, cfg.motionPeriod),
			}
		}
		parallelRows(n, func(ya, yb int) {
			invN := 1.0 / float64(n)
			for y := ya; y < yb; y++ {
				fy := (float64(y) + 0.5) * invN
				for x := 0; x < n; x++ {
					fx := (float64(x) + 0.5) * invN
					eta := 0.12 * math.Tanh(0.6*bath[y*n+x])
					var sum float64
					for _, c := range comps {
						phi := 2*math.Pi*(c.kx*fx+c.ky*fy+eta-c.kt*cfg.motionTau) + c.ph
						cs := math.Cos(phi)
						// Sharp trochoidal crest profile.
						crest := (math.Exp(sharp*cs) - 1.0) / math.Max(sharp, 0.2)
						sum += c.amp * crest
					}
					out[y*n+x] = sum
				}
			}
		})
	}

	out = boxBlurPeriodicFrac(out, n, smoothBlurRadius(n, 0.85))
	standardize(out)
	for i := range base {
		base[i] = base[i]*(1-mix) + out[i]*mix
	}
}
