package main

import (
	"image"
	"math"
)

// ============================================================================
// PHOTOREALISM ENGINE (P1–P4: PBR, Splatting, Caustics/Refraction, Optics)
// ============================================================================

func srgbToLinear(c float64) float64 {
	c = clampF(c, 0, 1)
	if c <= 0.04045 {
		return c / 12.92
	}
	return math.Pow((c+0.055)/1.055, 2.4)
}

func acesFilmic(x float64) float64 {
	if x <= 0 {
		return 0
	}
	// Narkowicz ACES curve rescaled slightly so mid-tones retain contrast.
	return clampF((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0, 1)
}

// softHighlightRolloff preserves shadow/midtone contrast for genomes using
// PBR or Refraction without explicit ACES Optics while compressing HDR peaks.
func softHighlightRolloff(x float64) float64 {
	if x <= 0 {
		return 0
	}
	if x <= 0.72 {
		return x
	}
	over := x - 0.72
	return clampF(0.72+0.28*(over/(over+0.35)), 0, 1)
}

type refractSurface struct {
	n     int
	wx    []float64
	wy    []float64
	caust []float64
}

func buildRefractSurface(cfg Genome) *refractSurface {
	const m = 256
	const mask = m - 1
	scale := clampF(cfg.Refract.WaveScale, 2.0, 12.0)
	h := make([]float64, m*m)
	const nWaves = 8
	type wComp struct{ kx, ky, amp, ph, kt float64 }
	var ws [nWaves]wComp
	for k := 0; k < nWaves; k++ {
		ang := cfg.SpecRot + float64(k)*0.785398 + (cellHash(cfg.Seed^0x3C79AC41, k, 1, 2)-0.5)*0.5
		freq := scale * (0.7 + 0.75*cellHash(cfg.Seed^0x3C79AC41, k, 3, 4))
		kx := math.Round(freq * math.Cos(ang))
		ky := math.Round(freq * math.Sin(ang))
		if kx == 0 && ky == 0 {
			kx = math.Max(2, math.Round(freq))
		}
		fMag := math.Hypot(kx, ky)
		kt := 0.0
		if cfg.motionWaves > 0 || cfg.motionFlow > 0 {
			kt = waveDispersionTurns(fMag, math.Max(cfg.motionWaves, cfg.motionFlow*0.8), cfg.motionPeriod)
		}
		ws[k] = wComp{
			kx:  kx,
			ky:  ky,
			amp: math.Pow(scale/math.Max(fMag, 1), 0.9),
			ph:  2 * math.Pi * cellHash(cfg.Seed^0x3C79AC41, k, 5, 6),
			kt:  kt,
		}
	}
	invM := 1.0 / float64(m)
	parallelRows(m, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			fy := (float64(y) + 0.5) * invM
			for x := 0; x < m; x++ {
				fx := (float64(x) + 0.5) * invM
				var s float64
				for _, w := range ws {
					s += w.amp * math.Cos(2*math.Pi*(w.kx*fx+w.ky*fy-w.kt*cfg.motionTau)+w.ph)
				}
				h[y*m+x] = s
			}
		}
	})
	standardize(h)

	wx, wy, caust := make([]float64, m*m), make([]float64, m*m), make([]float64, m*m)
	parallelRows(m, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			yp, ym := (y+1)&mask, (y-1)&mask
			for x := 0; x < m; x++ {
				xp, xm := (x+1)&mask, (x-1)&mask
				i := y*m + x
				gx := (h[y*m+xp] - h[y*m+xm]) * 0.5
				gy := (h[yp*m+x] - h[ym*m+x]) * 0.5
				wx[i], wy[i] = gx, gy
				// Optical ray convergence peaks where the wave surface is concave down
				// (-laplacian) AND interference ridges narrow gradient near wave troughs.
				lap := h[y*m+xp] + h[y*m+xm] + h[yp*m+x] + h[ym*m+x] - 4.0*h[i]
				focus := math.Max(0, -lap*1.35)
				filament := math.Pow(math.Max(0, 1.0-1.6*math.Hypot(gx, gy)), 2.4)
				caust[i] = math.Tanh(0.85*focus + 0.65*filament)
			}
		}
	})
	caust = boxBlurPeriodicFrac(caust, m, 0.85)
	return &refractSurface{n: m, wx: wx, wy: wy, caust: caust}
}

func (rs *refractSurface) sample(fx, fy float64) (wx, wy, caust float64) {
	u := frac(fx) * float64(rs.n)
	v := frac(fy) * float64(rs.n)
	return samplePeriodic(rs.wx, rs.n, u, v),
		samplePeriodic(rs.wy, rs.n, u, v),
		samplePeriodic(rs.caust, rs.n, u, v)
}

// shadePhotoreal renders the linear-HDR PBR + Material Splatting + Refraction/
// Caustics + ACES Optics pipeline for RenderVersion >= 8 when any photoreal
// module or wave/sun motion is active.
func shadePhotoreal(f specField, lut *paletteLUT, cfg Genome) *image.RGBA {
	width, height, padW := f.width, f.height, f.padW
	lum := f.lumF
	if lum == nil {
		lum = make([]float32, len(f.lum))
		for i, v := range f.lum {
			lum[i] = float32(v) / 255
		}
	}

	// Precompute transformed normalized height across width x height for O(1)
	// shadow raymarching, AO rings, Splat curvature, and DoF focus tests.
	hRaw := make([]float32, width*height)
	parallelRows(height, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			for x := 0; x < width; x++ {
				hRaw[y*width+x] = float32(applyTransform(float64(lum[y*padW+x]), cfg))
			}
		}
	})

	reliefGain := float64(maxInt(width, height)) / 256.0
	span := maxInt(int(reliefGain*1.75+0.5), 2)
	r1 := maxInt(2, 2*span)
	r2 := maxInt(4, 5*span)

	sampleHBilinear := func(fx, fy float64) float64 {
		fx = clampF(fx, 0, float64(width-1))
		fy = clampF(fy, 0, float64(height-1))
		x0, y0 := int(fx), int(fy)
		x1, y1 := minInt(x0+1, width-1), minInt(y0+1, height-1)
		tx, ty := fx-float64(x0), fy-float64(y0)
		a := float64(hRaw[y0*width+x0])
		b := float64(hRaw[y0*width+x1])
		c := float64(hRaw[y1*width+x0])
		d := float64(hRaw[y1*width+x1])
		return (a*(1-tx)+b*tx)*(1-ty) + (c*(1-tx)+d*tx)*ty
	}
	sampleLumRawBilinear := func(fx, fy float64) float64 {
		fx = clampF(fx, 0, float64(width-1))
		fy = clampF(fy, 0, float64(height-1))
		x0, y0 := int(fx), int(fy)
		x1, y1 := minInt(x0+1, width-1), minInt(y0+1, height-1)
		tx, ty := fx-float64(x0), fy-float64(y0)
		a := float64(lum[y0*padW+x0])
		b := float64(lum[y0*padW+x1])
		c := float64(lum[y1*padW+x0])
		d := float64(lum[y1*padW+x1])
		return (a*(1-tx)+b*tx)*(1-ty) + (c*(1-tx)+d*tx)*ty
	}
	sampleChromaBilinear := func(fx, fy float64) float64 {
		fx = clampF(fx, 0, float64(width-1))
		fy = clampF(fy, 0, float64(height-1))
		x0, y0 := int(fx), int(fy)
		x1, y1 := minInt(x0+1, width-1), minInt(y0+1, height-1)
		tx, ty := fx-float64(x0), fy-float64(y0)
		a := f.chroma[y0*padW+x0]
		b := f.chroma[y0*padW+x1]
		c := f.chroma[y1*padW+x0]
		d := f.chroma[y1*padW+x1]
		return (a*(1-tx)+b*tx)*(1-ty) + (c*(1-tx)+d*tx)*ty
	}

	pbrOn := cfg.PBR.Mode > 0
	splatOn := cfg.Splat.Mode > 0
	refractOn := cfg.Refract.Mode > 0
	opticsOn := cfg.Optics.Mode > 0
	isoOn := cfg.Iso.Mode > 0 && cfg.Iso.Mix > 0.001 && cfg.Iso.Count > 0.1
	iridOn := cfg.Irid.Mode > 0 && cfg.Irid.Strength > 0.001
	legacyRelief := !pbrOn && cfg.ReliefStrength > 0.001

	isoSharp := clampF(cfg.Iso.Sharpness, 0.3, 2.5)
	isoTanhInv := 1.0 / math.Tanh(isoSharp)
	iridThick := clampF(cfg.Irid.Thickness, 0.5, 5.0)
	iridStr := clampF(cfg.Irid.Strength, 0, 0.55)
	iridShine := clampF(cfg.Irid.Shininess, 1.5, 10.0)

	sunAz := cfg.ReliefAngle
	lxAz, lyAz := math.Cos(sunAz), math.Sin(sunAz)
	sunElev := 0.55
	if pbrOn {
		sunElev = cfg.PBR.SunElev
	} else if cfg.Vol.Mode > 0 {
		sunElev = cfg.Vol.SunElev
	}
	sunElev = clampF(sunElev+cfg.sunElevOff, 0.14, 1.32)
	lx := lxAz * math.Cos(sunElev)
	ly := lyAz * math.Cos(sunElev)
	lz := math.Sin(sunElev)
	// Half-vector between L and camera V=(0,0,1).
	hxV, hyV, hzV := lx, ly, lz+1.0
	hLen := math.Sqrt(hxV*hxV + hyV*hyV + hzV*hzV)
	hxV, hyV, hzV = hxV/hLen, hyV/hLen, hzV/hLen

	hScale := 1.0
	if pbrOn {
		hScale = clampF(cfg.PBR.HeightScale, 0.4, 2.5)
	}
	tanSun := math.Tan(sunElev) / math.Max(0.45, hScale)
	shadowStr := 0.0
	if pbrOn {
		shadowStr = clampF(cfg.PBR.Shadow, 0, 0.85)
	}
	aoStr := 0.0
	if pbrOn {
		aoStr = clampF(cfg.PBR.AO, 0, 0.80)
	}
	sssStr := 0.0
	if pbrOn {
		sssStr = clampF(cfg.PBR.SSS, 0, 0.70)
	}
	baseRough := 0.45
	baseMetal := 0.0
	if pbrOn {
		baseRough = clampF(cfg.PBR.Roughness, 0.14, 0.95)
		baseMetal = clampF(cfg.PBR.Metallic, 0, 1)
		if cfg.PBR.Mode == 2 && baseMetal < 0.35 {
			baseMetal = 0.75
		}
	}

	var refSurf *refractSurface
	var absR, absG, absB float64
	if refractOn {
		refSurf = buildRefractSurface(cfg)
		tr, tg, tb := oklchToSRGB(0.58, 0.16, cfg.Refract.TintHue)
		// Absorption coefficients equal inverse transmittance tint.
		absScale := clampF(cfg.Refract.Absorb, 0.1, 1.8)
		absR = (1.15 - srgbToLinear(tr)*0.85) * absScale
		absG = (1.15 - srgbToLinear(tg)*0.85) * absScale
		absB = (1.15 - srgbToLinear(tb)*0.85) * absScale
	}

	// Coordinate mapper aligned with spectralField isotropic framing for seamless drift.
	wpp := 1.0 / float64(maxInt(width, height))
	halfW := float64(width) * 0.5
	halfH := float64(height) * 0.5

	// Sun tint cools subtly at zenith and warms toward amber at low grazing elevations.
	warmth := clampF(1.0-sunElev/0.9, 0, 1)
	sunColR := 1.0 + 0.22*warmth
	sunColG := 0.97 + 0.02*warmth
	sunColB := 0.92 - 0.18*warmth
	skyColR, skyColG, skyColB := 0.42-0.08*warmth, 0.54, 0.76+0.10*(1-warmth)

	postProcess := opticsOn && (cfg.Optics.DoF > 0.01 || cfg.Optics.Dispersion > 0.01)
	var hdr []float32
	if postProcess {
		hdr = make([]float32, width*height*3)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, width, height))

	toneMap := func(c float64) float64 {
		if opticsOn {
			return acesFilmic(c * clampF(cfg.Optics.Exposure, 0.65, 1.55) * 1.12)
		}
		return softHighlightRolloff(c)
	}

	nScale := reliefGain * hScale * 2.35
	shadowDistRef := math.Max(1.0, reliefGain*44.0)

	parallelRows(height, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			fyTile := 0.5 + (float64(y)+0.5-halfH)*wpp + cfg.driftV
			for x := 0; x < width; x++ {
				linIdx := y*width + x
				h0 := float64(hRaw[linIdx])

				fxSub, fySub := float64(x), float64(y)
				var subDepth, shore, wetMask, caustic, surfFx float64
				var wxSurf, wySurf float64
				if refractOn {
					fxTile := 0.5 + (float64(x)+0.5-halfW)*wpp + cfg.driftU
					wxSurf, wySurf, caustic = refSurf.sample(fxTile, fyTile)
					waterLvl := clampF(cfg.Refract.Depth, 0.12, 0.92)
					if cfg.Refract.Mode == 1 {
						diff := waterLvl - h0
						subDepth = math.Max(0, diff)
						shore = smoothStepRange(0, 0.038, diff)
						wetMask = smoothStepRange(-0.075, 0.015, diff) * (1.0 - shore)
					} else {
						subDepth = clampF(0.25+0.65*(1.0-h0)*waterLvl, 0.08, 1.0)
						shore = 1.0
					}
					if shore > 0.005 {
						iorDelta := clampF(cfg.Refract.IOR-1.0, 0.05, 0.9)
						shift := iorDelta * (0.35 + subDepth) * 12.0 * reliefGain * shore
						fxSub = clampF(float64(x)-wxSurf*shift, 0, float64(width-1))
						fySub = clampF(float64(y)-wySurf*shift, 0, float64(height-1))
					}
				}

				sx, sy := x, y
				subSampled := refractOn && shore > 0.005
				fSpan := float64(span)
				var hSub, gx, gy float64
				if subSampled {
					hSub = sampleHBilinear(fxSub, fySub)
					fx0, fx1 := math.Max(0, fxSub-fSpan), math.Min(float64(width-1), fxSub+fSpan)
					fy0, fy1 := math.Max(0, fySub-fSpan), math.Min(float64(height-1), fySub+fSpan)
					gx = (sampleHBilinear(fx1, fySub) - sampleHBilinear(fx0, fySub)) / math.Max(1.0, fx1-fx0)
					gy = (sampleHBilinear(fxSub, fy1) - sampleHBilinear(fxSub, fy0)) / math.Max(1.0, fy1-fy0)
				} else {
					hSub = h0
					x0, x1 := maxInt(0, sx-span), minInt(width-1, sx+span)
					y0, y1 := maxInt(0, sy-span), minInt(height-1, sy+span)
					gx = (float64(hRaw[sy*width+x1]) - float64(hRaw[sy*width+x0])) / float64(maxInt(1, x1-x0))
					gy = (float64(hRaw[y1*width+sx]) - float64(hRaw[y0*width+sx])) / float64(maxInt(1, y1-y0))
				}
				gradMag := math.Hypot(gx, gy)
				worldGrad := gradMag * reliefGain

				// 2-ring neighborhood concavity for AO and crevice splatting.
				fr1, fr2 := float64(r1), float64(r2)
				avg1 := 0.25 * (sampleHBilinear(fxSub+fr1, fySub) + sampleHBilinear(fxSub-fr1, fySub) + sampleHBilinear(fxSub, fySub+fr1) + sampleHBilinear(fxSub, fySub-fr1))
				avg2 := 0.25 * (sampleHBilinear(fxSub+fr2, fySub+fr2) + sampleHBilinear(fxSub-fr2, fySub+fr2) + sampleHBilinear(fxSub+fr2, fySub-fr2) + sampleHBilinear(fxSub-fr2, fySub-fr2))
				concavity := 0.5*(avg1+avg2) - hSub

				lum01 := hSub
				if legacyRelief && fxSub > fSpan && fxSub < float64(width-1)-fSpan && fySub > fSpan && fySub < float64(height-1)-fSpan {
					dxl := (sampleLumRawBilinear(fxSub+fSpan, fySub) - sampleLumRawBilinear(fxSub-fSpan, fySub)) / (2 * fSpan)
					dyl := (sampleLumRawBilinear(fxSub, fySub+fSpan) - sampleLumRawBilinear(fxSub, fySub-fSpan)) / (2 * fSpan)
					lum01 = clampF(lum01+cfg.ReliefStrength*reliefGain*(dxl*lxAz+dyl*lyAz), 0, 1)
				}
				if isoOn {
					fx0, fx1 := math.Max(0, fxSub-fSpan), math.Min(float64(width-1), fxSub+fSpan)
					fy0, fy1 := math.Max(0, fySub-fSpan), math.Min(float64(height-1), fySub+fSpan)
					gxL := (sampleLumRawBilinear(fx1, fySub) - sampleLumRawBilinear(fx0, fySub)) / math.Max(1.0, fx1-fx0)
					gyL := (sampleLumRawBilinear(fxSub, fy1) - sampleLumRawBilinear(fxSub, fy0)) / math.Max(1.0, fy1-fy0)
					isoGrad := math.Max(gradMag, math.Hypot(gxL, gyL))
					omega := cfg.Iso.Count * isoGrad
					aa := math.Exp(-18.0 * omega * omega)
					sNorm := isoGrad * reliefGain * cfg.Iso.Count * 0.45
					cw := 1.0 / math.Sqrt(1.0+sNorm*sNorm)
					phase := 2.0 * math.Pi * cfg.Iso.Count * lum01
					band := math.Tanh(isoSharp*math.Sin(phase)) * isoTanhInv
					if cfg.Iso.Mode == 2 {
						band = 0.75*band + 0.25*math.Sin(2*phase)*aa
					}
					isoMix := clampF(cfg.Iso.Mix, 0, 0.65) * aa * cw
					lum01 = clampF(lum01+isoMix*0.18*band, 0, 1)
				}

				t := math.Pow(lum01, cfg.Gamma)
				if f.chroma != nil {
					ch := f.chroma[sy*padW+sx]
					if subSampled {
						ch = sampleChromaBilinear(fxSub, fySub)
					}
					t = clampF(t+cfg.ChromaStrength*ch, 0, 1)
				}
				rS, gS, bS := lut.at(t)
				cf := cfg.Colorfulness
				grayS := 0.2126*rS + 0.7152*gS + 0.0722*bS
				rS, gS, bS = grayS+(rS-grayS)*cf, grayS+(gS-grayS)*cf, grayS+(bS-grayS)*cf

				if iridOn {
					ndotlI := (gx*lxAz + gy*lyAz) * reliefGain
					slopeSat := math.Tanh(worldGrad * 3.0)
					dirSat := math.Tanh(ndotlI * 3.0)
					phi := 2.0 * math.Pi * (cfg.Irid.HuePhase + iridThick*(0.65*slopeSat+0.35*dirSat))
					L, A, B := srgbToOKLab(clampF(rS, 0, 1), clampF(gS, 0, 1), clampF(bS, 0, 1))
					filmEnv := iridStr * 0.11 * (0.35 + 0.65*slopeSat)
					A += filmEnv * math.Cos(phi)
					B += filmEnv * math.Sin(phi)
					specBase := math.Max(0, 0.5+0.5*dirSat)
					specI := math.Pow(specBase, iridShine) * slopeSat
					if cfg.Irid.Mode == 2 {
						L = clampF(L+iridStr*0.22*specI, 0, 1)
					} else {
						L = clampF(L+iridStr*0.10*specI, 0, 1)
					}
					rS, gS, bS = oklabToSRGB(L, A, B)
				}

				albR, albG, albB := srgbToLinear(rS), srgbToLinear(gS), srgbToLinear(bS)
				rough := baseRough
				metal := baseMetal

				// P2: Material splatting by slope, concavity, and altitude.
				if splatOn {
					sharp := clampF(cfg.Splat.Sharpness, 1.0, 5.0)
					mSlope := math.Pow(smoothStepRange(0.06, 0.48, worldGrad*(0.6+cfg.Splat.SlopeWeight)), sharp*0.55)
					mConcave := smoothStepRange(0.008, 0.11, concavity*(0.5+cfg.Splat.ConcaveWeight*1.8))
					mAlt := smoothStepRange(0.45, 0.94, lum01*(0.65+0.6*cfg.Splat.AltWeight)) * (1.0 - 0.55*mSlope)

					tint := cfg.Splat.TintShift
					if cfg.Splat.Mode == 1 {
						// Natural sediment/moss in crevices, mineral rock on cliffs, frost/highlight peaks.
						crevR, crevG, crevB := albR*(0.68-0.25*tint), albG*(0.84+0.15*tint), albB*(0.62+0.20*tint)
						cliffR, cliffG, cliffB := 0.24+0.4*albR, 0.23+0.35*albG, 0.22+0.32*albB
						peakR, peakG, peakB := albR+(0.92-albR)*0.55, albG+(0.94-albG)*0.55, albB+(0.96-albB)*0.55
						mixC := clampF(mConcave*cfg.Splat.ConcaveWeight, 0, 0.85)
						albR, albG, albB = albR*(1-mixC)+crevR*mixC, albG*(1-mixC)+crevG*mixC, albB*(1-mixC)+crevB*mixC
						mixS := clampF(mSlope*cfg.Splat.SlopeWeight, 0, 0.85)
						albR, albG, albB = albR*(1-mixS)+cliffR*mixS, albG*(1-mixS)+cliffG*mixS, albB*(1-mixS)+cliffB*mixS
						mixA := clampF(mAlt*cfg.Splat.AltWeight, 0, 0.80)
						albR, albG, albB = albR*(1-mixA)+peakR*mixA, albG*(1-mixA)+peakG*mixA, albB*(1-mixA)+peakB*mixA
					} else {
						// Mode 2: Verdigris / tarnish patina in hollows + polished gilding on ridges.
						patR, patG, patB := 0.10, 0.34+0.12*tint, 0.28-0.10*tint
						ridge := smoothStepRange(0.0, 0.08, -concavity) * (0.4 + 0.6*mAlt)
						mixC := clampF(mConcave*cfg.Splat.ConcaveWeight, 0, 0.82)
						albR, albG, albB = albR*(1-mixC)+patR*mixC, albG*(1-mixC)+patG*mixC, albB*(1-mixC)+patB*mixC
						albR, albG, albB = albR*(1+0.25*ridge), albG*(1+0.22*ridge), albB*(1+0.12*ridge)
						metal = clampF(metal*(1-0.65*mixC)+0.25*ridge, 0, 1)
					}
					rough = clampF(rough+(mSlope*0.35+mConcave*0.40-mAlt*0.25)*cfg.Splat.RoughContrast, 0.14, 0.95)
				}

				if wetMask > 0.01 {
					// Damp rock meniscus above waterline stays darker & glossier.
					wetDark := 1.0 - 0.32*wetMask
					albR, albG, albB = albR*wetDark, albG*wetDark, albB*wetDark
					rough = rough*(1.0-0.65*wetMask) + 0.14*(0.65*wetMask)
				}

				litR, litG, litB := albR, albG, albB

				// P1: 2.5D PBR normals + horizon cast shadows + AO + GGX + SSS.
				if pbrOn {
					nx, ny, nz := -gx*nScale, -gy*nScale, 1.0
					invN := 1.0 / math.Sqrt(nx*nx+ny*ny+nz*nz)
					nx, ny, nz = nx*invN, ny*invN, nz*invN

					shadow := 1.0
					if shadowStr > 0.01 {
						var maxOcc float64
						stepUnit := float64(span) * 2.1
						for st := 1; st <= 8; st++ {
							dist := float64(st) * stepUnit
							dh := sampleHBilinear(fxSub+dist*lxAz, fySub+dist*lyAz) - hSub
							if dh > 0 {
								slope := dh / (dist / shadowDistRef)
								occ := smoothStepRange(-0.08, 0.32, slope-tanSun)
								if occ > maxOcc {
									maxOcc = occ
								}
							}
						}
						shadow = clampF(1.0-shadowStr*maxOcc, 0.15, 1.0)
					}

					ao := clampF(1.0-aoStr*math.Max(0, concavity*6.5), 0.22, 1.0)
					ndotl := math.Max(0, nx*lx+ny*ly+nz*lz)
					ndoth := math.Max(0, nx*hxV+ny*hyV+nz*hzV)
					ndotv := math.Max(0.02, nz)

					f0R := 0.04*(1-metal) + albR*metal
					f0G := 0.04*(1-metal) + albG*metal
					f0B := 0.04*(1-metal) + albB*metal
					fresTerm := math.Pow(1.0-ndotv, 5)
					frR := f0R + (1.0-f0R)*fresTerm
					frG := f0G + (1.0-f0G)*fresTerm
					frB := f0B + (1.0-f0B)*fresTerm

					a := rough * rough
					a2 := a * a
					dDen := (ndoth*ndoth)*(a2-1.0) + 1.0
					D := a2 / (math.Pi * math.Max(1e-4, dDen*dDen))
					specEnv := math.Tanh(D*ndotl*shadow*0.16) * (1.1 + 0.5*metal)

					skyVis := ao * (0.45 + 0.55*nz)
					diffK := (1.0 - metal) * (0.85 - 0.35*frR)
					litR = albR*(diffK*(ndotl*shadow*sunColR*1.28+skyVis*skyColR*0.58)) + frR*specEnv*sunColR
					litG = albG*(diffK*(ndotl*shadow*sunColG*1.28+skyVis*skyColG*0.58)) + frG*specEnv*sunColG
					litB = albB*(diffK*(ndotl*shadow*sunColB*1.28+skyVis*skyColB*0.58)) + frB*specEnv*sunColB

					if metal > 0.08 {
						// Smooth reflected sky-horizon dome for liquid chrome / gold realism.
						rz := math.Max(-0.9, 2.0*ndotv*nz-1.0)
						rx, ry := 2.0*ndotv*nx, 2.0*ndotv*ny
						horiz := smoothStepRange(-0.25, 0.45, rz)
						sunAlign := math.Pow(math.Max(0, rx*lx+ry*ly+rz*lz), 2.5+4.0*(1-rough))
						envR := (0.14 + 0.42*horiz + 0.55*sunAlign) * sunColR
						envG := (0.16 + 0.48*horiz + 0.50*sunAlign) * sunColG
						envB := (0.20 + 0.62*horiz + 0.42*sunAlign) * sunColB
						envMix := metal * ao * (1.0 - 0.5*rough)
						litR += frR * envR * envMix
						litG += frG * envG * envMix
						litB += frB * envB * envMix
					}

					if sssStr > 0.01 {
						// Subsurface scattering glows through backlit ridges and convex lobes.
						ahH := sampleHBilinear(fxSub+fSpan*3.5*lxAz, fySub+fSpan*3.5*lyAz)
						thin := clampF(smoothStepRange(-0.02, 0.16, hSub-ahH+0.04)+0.45*math.Max(0, -concavity*4.5), 0, 1)
						wrap := clampF((ndotl+0.55)/1.55, 0.15, 1.0)
						sssGain := sssStr * thin * wrap * 0.75
						litR += math.Pow(math.Max(0.02, albR), 0.65) * sunColR * sssGain
						litG += math.Pow(math.Max(0.02, albG), 0.65) * sunColG * sssGain
						litB += math.Pow(math.Max(0.02, albB), 0.65) * sunColB * sssGain
					}
				} else if cfg.Vol.Mode > 0 && cfg.motionWaves == 0 && !refractOn && !splatOn {
					// Subtle atmospheric aerial perspective for unlit volumetric clouds.
					lift := clampF(0.95+0.18*hSub, 0.85, 1.18)
					litR, litG, litB = albR*lift, albG*lift, albB*lift
				}

				// P3: Submerged / crystal Beer-Lambert absorption, caustics & Fresnel reflection.
				if refractOn && shore > 0.005 {
					trR := 1.0 - shore + shore*math.Exp(-subDepth*absR*1.65)
					trG := 1.0 - shore + shore*math.Exp(-subDepth*absG*1.65)
					trB := 1.0 - shore + shore*math.Exp(-subDepth*absB*1.65)
					litR *= trR
					litG *= trG
					litB *= trB

					cAmp := clampF(cfg.Refract.Caustics, 0, 0.85) * shore * math.Exp(-0.45*subDepth) * caustic
					litR += cAmp * 0.85 * sunColR
					litG += cAmp * 0.92 * sunColG
					litB += cAmp * 0.95 * sunColB

					nwx, nwy, nwz := -wxSurf*0.85, -wySurf*0.85, 1.0
					invW := 1.0 / math.Sqrt(nwx*nwx+nwy*nwy+nwz*nwz)
					nwx, nwy, nwz = nwx*invW, nwy*invW, nwz*invW
					fresW := 0.025 + 0.85*math.Pow(1.0-clampF(nwz, 0, 1), 4.5)
					ndothW := math.Max(0, nwx*hxV+nwy*hyV+nwz*hzV)
					glintW := math.Tanh(math.Pow(ndothW, 42.0) * 0.85)
					surfFx = fresW * shore
					litR = litR*(1-0.55*surfFx) + surfFx*(0.32*skyColR+0.85*glintW*sunColR)
					litG = litG*(1-0.55*surfFx) + surfFx*(0.42*skyColG+0.85*glintW*sunColG)
					litB = litB*(1-0.55*surfFx) + surfFx*(0.58*skyColB+0.85*glintW*sunColB)
				}

				// A4: Travelling bioluminescent contour pulse when Waves motion is enabled.
				if cfg.motionWaves > 0 {
					cyc := float64(maxInt(1, int(math.Round(cfg.motionWaves))))
					if cfg.motionPeriod >= 4 {
						cyc = math.Min(cyc, float64(maxInt(1, cfg.motionPeriod/6)))
					}
					pulseWave := 0.5 + 0.5*math.Cos(2*math.Pi*(3.0*hSub-cyc*cfg.motionTau))
					pulse := math.Pow(pulseWave, 4.0) * clampF(cfg.motionWaves*0.22, 0, 0.55)
					litR += pulse * (0.25 + 0.75*albR)
					litG += pulse * (0.55 + 0.45*albG)
					litB += pulse * (0.65 + 0.35*albB)
				}

				outR := toneMap(litR)
				outG := toneMap(litG)
				outB := toneMap(litB)

				if postProcess {
					o := linIdx * 3
					hdr[o], hdr[o+1], hdr[o+2] = float32(outR), float32(outG), float32(outB)
				} else {
					if opticsOn && cfg.Optics.Vignette > 0.005 {
						nx := (float64(x) + 0.5 - halfW) / halfW
						ny := (float64(y) + 0.5 - halfH) / halfH
						vig := 1.0 - clampF(cfg.Optics.Vignette, 0, 0.45)*0.45*(nx*nx+ny*ny)
						outR *= vig
						outG *= vig
						outB *= vig
					}
					o := rgba.PixOffset(x, y)
					rgba.Pix[o] = quantizeDither(linearToSRGB(outR), x, y)
					rgba.Pix[o+1] = quantizeDither(linearToSRGB(outG), x, y)
					rgba.Pix[o+2] = quantizeDither(linearToSRGB(outB), x, y)
					rgba.Pix[o+3] = 255
				}
			}
		}
	})

	if !postProcess {
		return rgba
	}

	// Pass 2 (P4): Height-driven Bokeh DoF, chromatic dispersion, and optical vignette.
	const goldenAngle = 2.399963229728653
	const dofTaps = 16
	var tapCos, tapSin, tapRad [dofTaps]float64
	for k := 0; k < dofTaps; k++ {
		ang := float64(k) * goldenAngle
		tapRad[k] = math.Sqrt((float64(k) + 0.5) / float64(dofTaps))
		tapCos[k], tapSin[k] = math.Cos(ang), math.Sin(ang)
	}
	dofMax := clampF(cfg.Optics.DoF, 0, 0.65) * 5.8 * reliefGain
	focusDepth := clampF(cfg.Optics.FocusDepth, 0, 1)
	dispStr := clampF(cfg.Optics.Dispersion, 0, 0.5) * 1.15 * reliefGain
	vigStr := clampF(cfg.Optics.Vignette, 0, 0.45)

	sampleHDRChan := func(fx, fy float64, ch int) float64 {
		fx = clampF(fx, 0, float64(width-1))
		fy = clampF(fy, 0, float64(height-1))
		x0, y0 := int(fx), int(fy)
		x1, y1 := minInt(x0+1, width-1), minInt(y0+1, height-1)
		tx, ty := fx-float64(x0), fy-float64(y0)
		a := float64(hdr[(y0*width+x0)*3+ch])
		b := float64(hdr[(y0*width+x1)*3+ch])
		c := float64(hdr[(y1*width+x0)*3+ch])
		d := float64(hdr[(y1*width+x1)*3+ch])
		return (a*(1-tx)+b*tx)*(1-ty) + (c*(1-tx)+d*tx)*ty
	}

	sampleHDRRGB := func(fx, fy float64) (r, g, b float64) {
		fx = clampF(fx, 0, float64(width-1))
		fy = clampF(fy, 0, float64(height-1))
		x0, y0 := int(fx), int(fy)
		x1, y1 := minInt(x0+1, width-1), minInt(y0+1, height-1)
		tx, ty := fx-float64(x0), fy-float64(y0)
		o00, o10 := (y0*width+x0)*3, (y0*width+x1)*3
		o01, o11 := (y1*width+x0)*3, (y1*width+x1)*3
		w00, w10, w01, w11 := (1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty
		r = float64(hdr[o00])*w00 + float64(hdr[o10])*w10 + float64(hdr[o01])*w01 + float64(hdr[o11])*w11
		g = float64(hdr[o00+1])*w00 + float64(hdr[o10+1])*w10 + float64(hdr[o01+1])*w01 + float64(hdr[o11+1])*w11
		b = float64(hdr[o00+2])*w00 + float64(hdr[o10+2])*w10 + float64(hdr[o01+2])*w01 + float64(hdr[o11+2])*w11
		return r, g, b
	}

	parallelRows(height, func(ya, yb int) {
		for y := ya; y < yb; y++ {
			vy := (float64(y) + 0.5 - halfH) / halfH
			for x := 0; x < width; x++ {
				vx := (float64(x) + 0.5 - halfW) / halfW
				linIdx := y*width + x
				hc := float64(hRaw[linIdx])
				coc := math.Abs(hc - focusDepth)
				rad := clampF(dofMax*coc, 0, 11.0*reliefGain)

				rOut, gOut, bOut := float64(hdr[linIdx*3]), float64(hdr[linIdx*3+1]), float64(hdr[linIdx*3+2])
				if dofMix := smoothStepRange(0.15, 0.85, rad); dofMix > 0 {
					wSum := 1.0
					rAcc, gAcc, bAcc := rOut, gOut, bOut
					for k := 0; k < dofTaps; k++ {
						rr := rad * tapRad[k]
						fxTap := float64(x) + rr*tapCos[k]
						fyTap := float64(y) + rr*tapSin[k]
						hs := sampleHBilinear(fxTap, fyTap)
						// Prevent crisp distant background from bleeding across in-focus foreground.
						w := 1.0
						if hs > hc && math.Abs(hs-focusDepth) < coc {
							w = 0.25
						}
						tr, tg, tb := sampleHDRRGB(fxTap, fyTap)
						rAcc += w * tr
						gAcc += w * tg
						bAcc += w * tb
						wSum += w
					}
					rBlur, gBlur, bBlur := rAcc/wSum, gAcc/wSum, bAcc/wSum
					rOut = rOut*(1-dofMix) + rBlur*dofMix
					gOut = gOut*(1-dofMix) + gBlur*dofMix
					bOut = bOut*(1-dofMix) + bBlur*dofMix
				}

				if dispStr > 0.02 {
					rNorm := math.Hypot(vx, vy)
					dpx := dispStr * (0.6*rNorm + 0.5*coc)
					if dpx > 0.04 {
						invRN := dpx / math.Max(0.15, rNorm)
						dx, dy := vx*invRN, vy*invRN
						rOut = 0.35*rOut + 0.65*sampleHDRChan(float64(x)+dx, float64(y)+dy, 0)
						bOut = 0.35*bOut + 0.65*sampleHDRChan(float64(x)-dx, float64(y)-dy, 2)
					}
				}

				if vigStr > 0.005 {
					vig := 1.0 - vigStr*0.45*(vx*vx+vy*vy)
					rOut *= vig
					gOut *= vig
					bOut *= vig
				}

				o := rgba.PixOffset(x, y)
				rgba.Pix[o] = quantizeDither(linearToSRGB(rOut), x, y)
				rgba.Pix[o+1] = quantizeDither(linearToSRGB(gOut), x, y)
				rgba.Pix[o+2] = quantizeDither(linearToSRGB(bOut), x, y)
				rgba.Pix[o+3] = 255
			}
		}
	})

	return rgba
}
