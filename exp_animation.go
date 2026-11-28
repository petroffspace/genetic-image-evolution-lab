package main

import (
	"image"
	"math"
	"math/rand"
)

// ============================================================================
// EXPERIMENTAL ANIMATIONS (A1 Camera/Zoom, A3 Dual Advection, A5 Transitions)
// ============================================================================

// applyDualAdvect continuously flows src along a divergence-free curl-noise
// velocity field via two half-cycle offset triangular flowmap phases, so fluid,
// lava, foam, or clouds pour indefinitely while closing tau=0==1 bit-identically.
func applyDualAdvect(src []float64, n int, cfg Genome) []float64 {
	if cfg.motionAdvect <= 0.001 || cfg.RD.Mode > 0 {
		return src
	}
	w0 := 0.5 * (1.0 + math.Cos(2*math.Pi*cfg.motionTau))
	w1 := 1.0 - w0
	if w1 < 1e-9 {
		// tau == 0 or 1: exact identity without resampling blur.
		out := make([]float64, len(src))
		copy(out, src)
		return out
	}

	m := warpSideFor(cfg)
	mask := m - 1
	psi := warpNoise(cfg.Seed^0x71E2B3A4, 3.0, m)
	vx, vy := make([]float64, m*m), make([]float64, m*m)
	halfM := 0.5 * float64(m)
	var sqSum float64
	for y := 0; y < m; y++ {
		yp, ym := (y+1)&mask, (y-1)&mask
		for x := 0; x < m; x++ {
			xp, xm := (x+1)&mask, (x-1)&mask
			gx := (psi[y*m+xp] - psi[y*m+xm]) * halfM
			gy := (psi[yp*m+x] - psi[ym*m+x]) * halfM
			i := y*m + x
			vx[i], vy[i] = -gy, gx
			sqSum += gx*gx + gy*gy
		}
	}
	if rms := math.Sqrt(sqSum / float64(m*m)); rms > 1e-12 {
		invR := 1.0 / rms
		for i := range vx {
			vx[i] *= invR
			vy[i] *= invR
		}
	}

	srcMean, _ := meanSD(src)
	maxDisp := clampF(cfg.motionAdvect, 0, 4.0) * 0.042 * float64(n)
	psi0 := frac(cfg.motionTau+0.5) - 0.5
	psi1 := frac(cfg.motionTau) - 0.5
	d0, d1 := maxDisp*psi0, maxDisp*psi1
	toM := float64(m) / float64(n)
	invNorm := 1.0 / math.Sqrt(w0*w0+w1*w1)

	advectPt := func(px, py, disp float64) float64 {
		if math.Abs(disp) < 1e-7 {
			return samplePeriodic(src, n, px, py)
		}
		const steps = 3
		dt := disp / steps
		for s := 0; s < steps; s++ {
			u0 := samplePeriodic(vx, m, px*toM, py*toM)
			v0 := samplePeriodic(vy, m, px*toM, py*toM)
			mx, my := px-0.5*dt*u0, py-0.5*dt*v0
			um := samplePeriodic(vx, m, mx*toM, my*toM)
			vm := samplePeriodic(vy, m, mx*toM, my*toM)
			px -= dt * um
			py -= dt * vm
		}
		return samplePeriodic(src, n, px, py)
	}

	out := make([]float64, n*n)
	parallelRows(n, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			for x := 0; x < n; x++ {
				a0 := advectPt(float64(x), float64(y), d0) - srcMean
				a1 := advectPt(float64(x), float64(y), d1) - srcMean
				out[y*n+x] = srcMean + (w0*a0+w1*a1)*invNorm
			}
		}
	})
	return out
}

// ============================================================================
// A1: 2.5D PARALLAX ORBIT, DOLLY & INFINITE SHEPARD FRACTAL ZOOM
// ============================================================================

// resampleCameraTile replaces resampleTileNV when an animated camera rig is
// active (camMode 1: 2.5D relief parallax orbit, camMode 2: cinematic dolly &
// sway, camMode 3: seamless infinite Shepard-tone octave zoom).
func resampleCameraTile(srcs [][]float64, tile, srcStride, dw, dh, dstStride, dstRows int,
	tw *tileWarp, tf *tileFold, offU, offV float64, cfg Genome) [][]float64 {
	nf := len(srcs)
	ft := float64(tile)
	long := float64(maxInt(dw, dh))
	wpp := ft / long
	amp := clampF(cfg.camAmp, 0, 3.5)
	th := 2 * math.Pi * cfg.motionTau

	// Fast identity exit at loop boundaries (tau == 0 or 1) for finite camera modes.
	if cfg.camMode == 1 || cfg.camMode == 2 {
		if amp <= 1e-6 || (math.Abs(math.Sin(th)) < 1e-9 && math.Abs(1.0-math.Cos(th)) < 1e-9) {
			return resampleTileNV(srcs, tile, srcStride, dw, dh, dstStride, dstRows, tw, tf, offU, offV, cfg.RenderVersion >= 7)
		}
	}

	outs := make([][]float64, nf)
	for k := range outs {
		outs[k] = make([]float64, dstStride*dstRows)
	}

	srcMeans := make([]float64, nf)
	for k, s := range srcs {
		srcMeans[k], _ = meanSD(s)
	}
	hMean, hSD := cfg.canonMean, cfg.canonSD
	if !cfg.canonFix {
		hMean, hSD = meanSD(srcs[0])
	}
	if hSD < 1e-12 {
		hSD = 1
	}

	mask := tile - 1
	pow2Tile := tile&(tile-1) == 0
	sampRaw := func(u, v float64, out []float64) {
		var x0, y0, x1, y1 int
		var tu, tv float64
		if pow2Tile {
			fu, fv := math.Floor(u), math.Floor(v)
			iu, iv := int(fu), int(fv)
			tu, tv = u-fu, v-fv
			x0, y0 = iu&mask, iv&mask
			x1, y1 = (iu+1)&mask, (iv+1)&mask
		} else {
			uu := math.Mod(u, ft)
			if uu < 0 {
				uu += ft
			}
			vv := math.Mod(v, ft)
			if vv < 0 {
				vv += ft
			}
			iu, iv := int(uu), int(vv)
			tu, tv = uu-float64(iu), vv-float64(iv)
			x0, y0 = iu%tile, iv%tile
			x1, y1 = (iu+1)%tile, (iv+1)%tile
		}
		for k, src := range srcs {
			a := src[y0*srcStride+x0]
			b := src[y0*srcStride+x1]
			c := src[y1*srcStride+x0]
			d := src[y1*srcStride+x1]
			out[k] = (a*(1-tu)+b*tu)*(1-tv) + (c*(1-tu)+d*tu)*tv
		}
	}

	transformPt := func(u, v float64) (float64, float64) {
		if tf != nil {
			u, v = tf.apply(u, v)
		}
		if tw != nil {
			u, v = tw.apply(u, v)
		}
		return u + offU, v + offV
	}

	sampleXF := func(u, v, subScale float64, out, tmp []float64) {
		stepScale := wpp * subScale
		if stepScale <= 1.25 {
			tu, tv := transformPt(u, v)
			sampRaw(tu, tv, out)
			return
		}
		// 2x2 sub-pixel footprint anti-aliasing when zoomed out.
		for k := range out {
			out[k] = 0
		}
		hStep := 0.25 * stepScale
		offs := [2]float64{-hStep, hStep}
		for _, oy := range offs {
			for _, ox := range offs {
				tu, tv := transformPt(u+ox, v+oy)
				sampRaw(tu, tv, tmp)
				for k := range out {
					out[k] += tmp[k] * 0.25
				}
			}
		}
	}

	heightAtUV := func(u, v float64, tmp []float64) float64 {
		tu, tv := transformPt(u, v)
		sampRaw(tu, tv, tmp)
		return clampF((tmp[0]-hMean)/(3.0*hSD)+0.5, 0, 1)
	}

	switch cfg.camMode {
	case 1:
		// 2.5D Parallax Orbit: closed elliptical camera orbit with 6-step
		// relief ray-marching + secant refinement over surface height.
		camDX := amp * 0.055 * ft * math.Sin(th)
		camDY := amp * 0.040 * ft * 0.5 * (1.0 - math.Cos(th))
		parallelRows(dh, func(ya, yb int) {
			acc, tmp := make([]float64, nf), make([]float64, nf)
			const raySteps = 6
			ds := 1.0 / raySteps
			for y := ya; y < yb; y++ {
				oy := ft/2 + (float64(y)+0.5-float64(dh)/2)*wpp
				for x := 0; x < dw; x++ {
					ox := ft/2 + (float64(x)+0.5-float64(dw)/2)*wpp
					// Center height around neutral depth 0.5 (relief spans [-0.5, +0.5]).
					prevS, curS := 0.0, 0.0
					prevDiff := 0.0
					for s := 0; s <= raySteps; s++ {
						dFrac := float64(s)*ds - 0.5
						u := ox + dFrac*camDX
						v := oy + dFrac*camDY
						hVal := heightAtUV(u, v, tmp)
						rayH := 1.0 - float64(s)*ds
						diff := rayH - hVal
						if s > 0 && diff <= 0 {
							// Linearize intersection crossing between prevS and s*ds.
							den := prevDiff - diff
							tCross := 0.5
							if math.Abs(den) > 1e-6 {
								tCross = clampF(prevDiff/den, 0, 1)
							}
							curS = prevS + tCross*ds
							break
						}
						prevS = float64(s) * ds
						prevDiff = diff
						curS = prevS
					}
					hitFrac := curS - 0.5
					hitU := ox + hitFrac*camDX
					hitV := oy + hitFrac*camDY
					sampleXF(hitU, hitV, 1.0, acc, tmp)
					for k := range outs {
						outs[k][y*dstStride+x] = acc[k]
					}
				}
			}
		})

	case 2:
		// Cinematic Dolly & Horizon Sway with subtle radial height parallax.
		zoom := math.Exp(0.22 * amp * 0.5 * (1.0 - math.Cos(th)))
		bank := 0.08 * amp * math.Sin(th)
		cosB, sinB := math.Cos(bank), math.Sin(bank)
		push := 0.032 * ft * amp * 0.5 * (1.0 - math.Cos(th))
		invZoom := 1.0 / zoom
		parallelRows(dh, func(ya, yb int) {
			acc, tmp := make([]float64, nf), make([]float64, nf)
			for y := ya; y < yb; y++ {
				dy0 := (float64(y) + 0.5 - float64(dh)/2) * wpp
				for x := 0; x < dw; x++ {
					dx0 := (float64(x) + 0.5 - float64(dw)/2) * wpp
					rx := (dx0*cosB - dy0*sinB) * invZoom
					ry := (dx0*sinB + dy0*cosB) * invZoom
					u0, v0 := ft/2+rx, ft/2+ry
					hVal := heightAtUV(u0, v0, tmp)
					rLen := math.Hypot(rx, ry)
					if rLen > 1e-6 && push > 0 {
						pOff := push * (0.5 - hVal) / (ft * 0.5)
						u0 += rx * pOff
						v0 += ry * pOff
					}
					sampleXF(u0, v0, invZoom, acc, tmp)
					for k := range outs {
						outs[k][y*dstStride+x] = acc[k]
					}
				}
			}
		})

	default:
		// camMode == 3: Infinite Shepard-Tone Fractal Zoom over 4 octave scales.
		octRate := float64(clampi(int(math.Round(amp)), 1, 3))
		phi := frac(octRate * cfg.motionTau)
		type octLayer struct{ scale, w float64 }
		var layers [4]octLayer
		var wSqSum float64
		for j, kOct := range [4]int{-1, 0, 1, 2} {
			uExp := float64(kOct) - phi // in [-2, +2)
			w := 0.5 * (1.0 + math.Cos(math.Pi*uExp/2.0))
			layers[j] = octLayer{scale: math.Pow(2.0, -uExp), w: w}
			wSqSum += w * w
		}
		invNorm := 1.0 / math.Sqrt(math.Max(1e-6, wSqSum))
		parallelRows(dh, func(ya, yb int) {
			acc, tmp, sum := make([]float64, nf), make([]float64, nf), make([]float64, nf)
			for y := ya; y < yb; y++ {
				dy := (float64(y) + 0.5 - float64(dh)/2) * wpp
				for x := 0; x < dw; x++ {
					dx := (float64(x) + 0.5 - float64(dw)/2) * wpp
					for k := range sum {
						sum[k] = 0
					}
					for _, lay := range layers {
						if lay.w <= 1e-5 {
							continue
						}
						sampleXF(ft/2+dx*lay.scale, ft/2+dy*lay.scale, lay.scale, acc, tmp)
						for k := range sum {
							sum[k] += lay.w * (acc[k] - srcMeans[k])
						}
					}
					for k := range outs {
						outs[k][y*dstStride+x] = srcMeans[k] + sum[k]*invNorm
					}
				}
			}
		})
	}

	return outs
}

// ============================================================================
// A5: PHYSICAL TRANSITION MODES (flood, vortex, fracture, focus)
// ============================================================================

func sampleRGBA(img *image.RGBA, x, y float64) (r, g, b float64) {
	bnd := img.Bounds()
	w, h := bnd.Dx(), bnd.Dy()
	x = mirrorCoord(x, w)
	y = mirrorCoord(y, h)
	x0, y0 := int(x), int(y)
	x1, y1 := minInt(x0+1, w-1), minInt(y0+1, h-1)
	tx, ty := x-float64(x0), y-float64(y0)
	pix := img.Pix
	o00 := y0*img.Stride + x0*4
	o10 := y0*img.Stride + x1*4
	o01 := y1*img.Stride + x0*4
	o11 := y1*img.Stride + x1*4
	for ch := 0; ch < 3; ch++ {
		top := float64(pix[o00+ch])*(1-tx) + float64(pix[o10+ch])*tx
		bot := float64(pix[o01+ch])*(1-tx) + float64(pix[o11+ch])*tx
		v := top*(1-ty) + bot*ty
		switch ch {
		case 0:
			r = v
		case 1:
			g = v
		case 2:
			b = v
		}
	}
	return r, g, b
}

// renderEndpointWithHeight renders g cleanly at width x height and simultaneously
// returns a normalized [0,1] geometric height buffer matching pixel coords for
// terrain-aware transitions such as Rising Tide / Flood.
func renderEndpointWithHeight(g Genome, width, height int) (*image.RGBA, []float32) {
	fg := g
	fg.MutationRate, fg.MutationPower = 0, 0
	ss := supersampleFactor(fg, fieldTile, width, height)
	cw, ch := width*ss, height*ss
	f := spectralField(cw, ch, rand.New(rand.NewSource(fg.Seed)), fg)
	var big *image.RGBA
	stage("colorize", func() { big = colorizeField(f, rand.New(rand.NewSource(fg.Seed)), fg) })
	img := big
	if ss > 1 {
		stage("downsample", func() { img = downsampleImage(big, width, height) })
	}
	h := make([]float32, width*height)
	invSS2 := 1.0 / float64(ss*ss)
	parallelRows(height, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			for x := 0; x < width; x++ {
				var sum float64
				for dy := 0; dy < ss; dy++ {
					row := (y*ss + dy) * f.padW
					for dx := 0; dx < ss; dx++ {
						var v float64
						if f.lumF != nil {
							v = float64(f.lumF[row+x*ss+dx])
						} else {
							v = float64(f.lum[row+x*ss+dx]) / 255.0
						}
						sum += applyTransform(v, fg)
					}
				}
				h[y*width+x] = float32(sum * invSS2)
			}
		}
	})
	return img, h
}

func renderFloodTransition(imgA, imgB *image.RGBA, hA, hB []float32, e float64, seed int64) *image.RGBA {
	e = clampF(e, 0, 1)
	if e <= 0 {
		return imgA
	}
	if e >= 1 {
		return imgB
	}
	bnd := imgA.Bounds()
	w, h := bnd.Dx(), bnd.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	maxSide := float64(maxInt(w, h))
	ph1 := 2 * math.Pi * cellHash(seed^0xF100D1, 1, 2, 3)
	ph2 := 2 * math.Pi * cellHash(seed^0xF100D2, 4, 5, 6)

	prioBuf := make([]float64, w*h)
	parallelRows(h, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			ny := float64(y) / maxSide
			for x := 0; x < w; x++ {
				nx := float64(x) / maxSide
				idx := y*w + x
				ha, hb := 0.5, 0.5
				if len(hA) == w*h {
					ha = float64(hA[idx])
				}
				if len(hB) == w*h {
					hb = float64(hB[idx])
				}
				rip := math.Sin(2*math.Pi*(6.0*nx+4.0*ny-1.5*e)+ph1) +
					0.5*math.Cos(2*math.Pi*(10.0*ny-7.0*nx+2.0*e)+ph2)
				prioBuf[idx] = 0.72*ha + 0.28*(1.0-hb) + 0.025*rip
			}
		}
	})
	pMin, pMax := minMaxParallel(prioBuf)
	pRange := math.Max(1e-4, pMax-pMin)
	band := math.Min(0.09, math.Max(0.004, 0.5*pRange))
	level := pMin - 0.5*band + (pRange+band)*e

	parallelRows(h, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			ny := float64(y) / maxSide
			for x := 0; x < w; x++ {
				nx := float64(x) / maxSide
				idx := y*w + x
				m := smoothStepRange(-0.5*band, 0.5*band, level-prioBuf[idx])
				foam := 4.0 * m * (1.0 - m)

				// Refract emerging image slightly along shoreline ripples.
				off := foam * 0.015 * maxSide
				bx := float64(x) + off*math.Cos(2*math.Pi*(8*nx+ph1))
				by := float64(y) + off*math.Sin(2*math.Pi*(8*ny+ph2))

				oA := y*imgA.Stride + x*4
				br, bg, bb := sampleRGBA(imgB, bx, by)
				ar, ag, ab := float64(imgA.Pix[oA]), float64(imgA.Pix[oA+1]), float64(imgA.Pix[oA+2])

				r := ar*(1-m) + br*m + foam*32.0
				g := ag*(1-m) + bg*m + foam*44.0
				b := ab*(1-m) + bb*m + foam*52.0

				o := out.PixOffset(x, y)
				out.Pix[o] = clampByte(int(r + 0.5))
				out.Pix[o+1] = clampByte(int(g + 0.5))
				out.Pix[o+2] = clampByte(int(b + 0.5))
				out.Pix[o+3] = 255
			}
		}
	})
	return out
}

func renderVortexTransition(imgA, imgB *image.RGBA, e float64, seed int64) *image.RGBA {
	e = clampF(e, 0, 1)
	if e <= 0 {
		return imgA
	}
	if e >= 1 {
		return imgB
	}
	const gm = 128
	const mask = gm - 1
	psi := warpNoise(seed^0x5047E8, 2.5, gm)
	vx, vy := make([]float64, gm*gm), make([]float64, gm*gm)
	halfM := 0.5 * float64(gm)
	var sqSum float64
	for y := 0; y < gm; y++ {
		yp, ym := (y+1)&mask, (y-1)&mask
		for x := 0; x < gm; x++ {
			xp, xm := (x+1)&mask, (x-1)&mask
			gx := (psi[y*gm+xp] - psi[y*gm+xm]) * halfM
			gy := (psi[yp*gm+x] - psi[ym*gm+x]) * halfM
			i := y*gm + x
			vx[i], vy[i] = -gy, gx
			sqSum += gx*gx + gy*gy
		}
	}
	if rms := math.Sqrt(sqSum / float64(gm*gm)); rms > 1e-12 {
		invR := 1.0 / rms
		for i := range vx {
			vx[i] *= invR
			vy[i] *= invR
		}
	}

	bnd := imgA.Bounds()
	w, h := bnd.Dx(), bnd.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	maxSide := float64(maxInt(w, h))
	swirl := math.Sin(math.Pi*e) * 0.095 * maxSide
	mix := smoothstep01(e)
	toM := float64(gm) / maxSide

	traceRGB := func(img *image.RGBA, px, py, disp float64) (r, g, b float64) {
		const steps = 4
		dt := disp / steps
		for s := 0; s < steps; s++ {
			u0 := samplePeriodic(vx, gm, px*toM, py*toM)
			v0 := samplePeriodic(vy, gm, px*toM, py*toM)
			mx, my := px-0.5*dt*u0, py-0.5*dt*v0
			um := samplePeriodic(vx, gm, mx*toM, my*toM)
			vm := samplePeriodic(vy, gm, mx*toM, my*toM)
			px -= dt * um
			py -= dt * vm
		}
		return sampleRGBA(img, px, py)
	}

	parallelRows(h, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			for x := 0; x < w; x++ {
				ar, ag, ab := traceRGB(imgA, float64(x), float64(y), swirl)
				br, bg, bb := traceRGB(imgB, float64(x), float64(y), -swirl)
				o := out.PixOffset(x, y)
				out.Pix[o] = clampByte(int(ar*(1-mix) + br*mix + 0.5))
				out.Pix[o+1] = clampByte(int(ag*(1-mix) + bg*mix + 0.5))
				out.Pix[o+2] = clampByte(int(ab*(1-mix) + bb*mix + 0.5))
				out.Pix[o+3] = 255
			}
		}
	})
	return out
}

func renderFractureTransition(imgA, imgB *image.RGBA, e float64, seed int64) *image.RGBA {
	e = clampF(e, 0, 1)
	if e <= 0 {
		return imgA
	}
	if e >= 1 {
		return imgB
	}
	bnd := imgA.Bounds()
	w, h := bnd.Dx(), bnd.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))

	const cells = 6
	pts := cellPoints(phaseSource{seed: seed ^ 0xF8AC71}, cells, 0.85)
	// Store per-cell stagger time & crystal facet shift vector, normalized to [0, 0.72]
	// so transition duration [0, 1] has zero stalled frames at either endpoint.
	cellStart := make([]float64, cells*cells)
	cellAng := make([]float64, cells*cells)
	minS, maxS := math.Inf(1), math.Inf(-1)
	for iy := 0; iy < cells; iy++ {
		for ix := 0; ix < cells; ix++ {
			idx := iy*cells + ix
			rCen := math.Hypot((float64(ix)+0.5)/cells-0.5, (float64(iy)+0.5)/cells-0.5) * math.Sqrt2
			s := 0.55*rCen + 0.45*cellHash(seed^0xF8AC72, ix, iy, 9)
			cellStart[idx] = s
			if s < minS {
				minS = s
			}
			if s > maxS {
				maxS = s
			}
			cellAng[idx] = 2 * math.Pi * cellHash(seed^0xF8AC73, ix, iy, 11)
		}
	}
	spanS := math.Max(1e-6, maxS-minS)
	for i := range cellStart {
		cellStart[i] = 0.72 * (cellStart[i] - minS) / spanS
	}

	maxSide := float64(maxInt(w, h))
	invW, invH := 1.0/float64(w), 1.0/float64(h)

	parallelRows(h, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			fy := (float64(y) + 0.5) * invH
			gy := fy * float64(cells)
			iy := int(math.Floor(gy))
			for x := 0; x < w; x++ {
				fx := (float64(x) + 0.5) * invW
				gx := fx * float64(cells)
				ix := int(math.Floor(gx))

				d1Sq, d2Sq := math.Inf(1), math.Inf(1)
				var px1, py1, px2, py2 float64
				var cIdx int
				for dy := -1; dy <= 1; dy++ {
					ny := iy + dy
					wy := ((ny % cells) + cells) % cells
					for dx := -1; dx <= 1; dx++ {
						nx := ix + dx
						wx := ((nx % cells) + cells) % cells
						pt := pts[wy*cells+wx]
						px, py := float64(nx)+pt[0], float64(ny)+pt[1]
						rx, ry := gx-px, gy-py
						d2 := rx*rx + ry*ry
						if d2 < d1Sq {
							d2Sq, px2, py2 = d1Sq, px1, py1
							d1Sq, px1, py1 = d2, px, py
							cIdx = wy*cells + wx
						} else if d2 < d2Sq {
							d2Sq, px2, py2 = d2, px, py
						}
					}
				}
				mx, my := 0.5*(px1+px2), 0.5*(py1+py2)
				vx, vy := px2-px1, py2-py1
				edge := 0.0
				if norm := math.Hypot(vx, vy); norm > 1e-8 {
					edge = math.Max(0, ((mx-gx)*vx+(my-gy)*vy)/norm)
				}

				u := clampF((e-cellStart[cIdx])/0.28, 0, 1)
				us := smoothstep01(u)
				shift := math.Sin(math.Pi*us) * 0.035 * maxSide
				ca, sa := math.Cos(cellAng[cIdx]), math.Sin(cellAng[cIdx])
				glint := (1.0 - smoothStepRange(0, 0.08, edge)) * math.Sin(math.Pi*us) * 95.0

				ar, ag, ab := sampleRGBA(imgA, float64(x)-ca*shift, float64(y)-sa*shift)
				br, bg, bb := sampleRGBA(imgB, float64(x)+ca*shift, float64(y)+sa*shift)

				o := out.PixOffset(x, y)
				out.Pix[o] = clampByte(int(ar*(1-us) + br*us + glint + 0.5))
				out.Pix[o+1] = clampByte(int(ag*(1-us) + bg*us + glint*0.95 + 0.5))
				out.Pix[o+2] = clampByte(int(ab*(1-us) + bb*us + glint*1.10 + 0.5))
				out.Pix[o+3] = 255
			}
		}
	})
	return out
}

func renderFocusTransition(imgA, imgB *image.RGBA, e float64) *image.RGBA {
	e = clampF(e, 0, 1)
	if e <= 0 {
		return imgA
	}
	if e >= 1 {
		return imgB
	}
	bnd := imgA.Bounds()
	w, h := bnd.Dx(), bnd.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))

	blurEnv := math.Sin(math.Pi * e)
	mix := smoothstep01(e)
	reliefGain := float64(maxInt(w, h)) / 256.0
	rad := blurEnv * 10.0 * reliefGain

	const taps = 16
	const goldenAngle = 2.399963229728653
	var tCos, tSin, tRad [taps]float64
	for k := 0; k < taps; k++ {
		ang := float64(k) * goldenAngle
		tRad[k] = math.Sqrt((float64(k) + 0.5) / float64(taps))
		tCos[k], tSin[k] = math.Cos(ang), math.Sin(ang)
	}

	hw, hh := float64(w)*0.5, float64(h)*0.5
	zoomA := 1.0 + 0.05*e
	zoomB := 1.0 + 0.05*(1.0-e)

	bokehLin := func(img *image.RGBA, x, y int, zoom float64) (r, g, b float64) {
		cx := hw + (float64(x)+0.5-hw)/zoom - 0.5
		cy := hh + (float64(y)+0.5-hh)/zoom - 0.5
		if rad < 0.35 {
			r0, g0, b0 := sampleRGBA(img, cx, cy)
			return srgbToLinear(r0 / 255.0), srgbToLinear(g0 / 255.0), srgbToLinear(b0 / 255.0)
		}
		var rS, gS, bS float64
		for k := 0; k < taps; k++ {
			rr := rad * tRad[k]
			sr, sg, sb := sampleRGBA(img, cx+rr*tCos[k], cy+rr*tSin[k])
			lr, lg, lb := srgbToLinear(sr/255.0), srgbToLinear(sg/255.0), srgbToLinear(sb/255.0)
			// Subtle bright-highlight bokeh blooming.
			wB := 1.0 + 0.65*(0.2126*lr+0.7152*lg+0.0722*lb)
			rS += lr * wB
			gS += lg * wB
			bS += lb * wB
		}
		inv := 1.0 / float64(taps)
		return rS * inv, gS * inv, bS * inv
	}

	parallelRows(h, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			for x := 0; x < w; x++ {
				ar, ag, ab := bokehLin(imgA, x, y, zoomA)
				br, bg, bb := bokehLin(imgB, x, y, zoomB)
				// Smoothly pull out highlight bloom back into [0,1].
				lr := softHighlightRolloff(ar*(1-mix) + br*mix)
				lg := softHighlightRolloff(ag*(1-mix) + bg*mix)
				lb := softHighlightRolloff(ab*(1-mix) + bb*mix)
				o := out.PixOffset(x, y)
				out.Pix[o] = quantizeDither(linearToSRGB(lr), x, y)
				out.Pix[o+1] = quantizeDither(linearToSRGB(lg), x, y)
				out.Pix[o+2] = quantizeDither(linearToSRGB(lb), x, y)
				out.Pix[o+3] = 255
			}
		}
	})
	return out
}
