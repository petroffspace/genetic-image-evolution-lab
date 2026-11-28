package main

import (
	"math"
	"math/rand"
)

// ============================================================================
// EXPERIMENTAL FEATURE GENES (RenderVersion >= 8)
// ============================================================================

// ErosionSpec describes resolution-invariant periodic Eulerian hydraulic and
// thermal erosion on the structure tile.
//
//	Mode 1: hydraulic stream-power river incision + sediment deposition.
//	Mode 2: hydraulic + thermal talus slumping for sharp ridges and scree fans.
type ErosionSpec struct {
	Mode     int     `json:"mode,omitempty"`
	Steps    int     `json:"steps,omitempty"`    // 8..22 simulation iterations
	Strength float64 `json:"strength,omitempty"` // 0.25..0.95 erosion power
	Talus    float64 `json:"talus,omitempty"`    // 0.30..0.90 thermal slumping weight
	Mix      float64 `json:"mix,omitempty"`      // 0.30..0.80 blend into base field
}

// VolSpec describes a periodic multi-slab volumetric cloud / nebula raymarcher
// with Beer-Lambert self-shadowing and Henyey-Greenstein forward scattering.
//
//	Mode 1: cumulus / atmospheric storm cloud deck with backlit silver linings.
//	Mode 2: cosmic emission nebula and backlit dust pillars.
type VolSpec struct {
	Mode       int     `json:"mode,omitempty"`
	Density    float64 `json:"density,omitempty"`    // 0.6..2.4 extinction multiplier
	Anisotropy float64 `json:"anisotropy,omitempty"` // 0.25..0.75 Henyey-Greenstein g
	Steps      int     `json:"steps,omitempty"`      // 6..10 optical slab steps
	SunElev    float64 `json:"sun_elev,omitempty"`   // 0.18..1.05 rad elevation
	Mix        float64 `json:"mix,omitempty"`        // 0.28..0.72 blend into base field
}

// TuringSpec describes multi-scale FFT activator-inhibitor Difference-of-Gaussians
// morphogenesis on a periodic 256x256 cascade.
//
//	Mode 1: isotropic multi-scale spots / coral / labyrinthine Turing cascades.
//	Mode 2: anisotropic oriented skin / fingerprint whorls along SpecRot.
type TuringSpec struct {
	Mode    int     `json:"mode,omitempty"`
	Scales  int     `json:"scales,omitempty"`  // 2..3 coupled octaves
	Radius  float64 `json:"radius,omitempty"`  // 5.0..16.0 base frequency cycles/tile
	Sharpen float64 `json:"sharpen,omitempty"` // 0.9..2.2 reaction gain
	Steps   int     `json:"steps,omitempty"`   // 4..9 cascade steps
	Mix     float64 `json:"mix,omitempty"`     // 0.25..0.65 blend into base field
}

// FracSpec describes cellular fracture tessellation and dendritic venation.
//
//	Mode 1: hierarchical Voronoi mud/glaze cracks with concave saucer bevels.
//	Mode 2: multi-octave warped dendritic crystal / frost / leaf veins.
type FracSpec struct {
	Mode    int     `json:"mode,omitempty"`
	Density float64 `json:"density,omitempty"` // 3.0..10.0 primary cells or base frequency
	Subdiv  float64 `json:"subdiv,omitempty"`  // 0.15..0.75 secondary fracture probability
	Lip     float64 `json:"lip,omitempty"`     // 0.15..0.75 curled bevel / saucer height
	Width   float64 `json:"width,omitempty"`   // 0.04..0.14 normalized crack width
	Mix     float64 `json:"mix,omitempty"`     // 0.25..0.65 blend into base field
}

// WaveSpec describes physical wave tank refraction and gravity-capillary swell.
//
//	Mode 1: multi-emitter coherent circular waves refracting over smooth terrain.
//	Mode 2: directional gravity-capillary trochoidal ocean waves.
type WaveSpec struct {
	Mode       int     `json:"mode,omitempty"`
	Sources    int     `json:"sources,omitempty"`    // 2..5 point emitters (Mode 1)
	Wavelength float64 `json:"wavelength,omitempty"` // 4.0..12.0 cycles/tile
	Sharpness  float64 `json:"sharpness,omitempty"`  // 0.20..0.85 trochoidal peak sharpening
	Mix        float64 `json:"mix,omitempty"`        // 0.20..0.55 blend into base field
}

// PBRSpec describes 2.5D physically based rendering with GGX microfacet specular,
// horizon-marched soft heightfield shadows, crevice AO, and subsurface scattering.
//
//	Mode 1: dielectric / mineral / organic surface (stone, jade, snow, foliage).
//	Mode 2: conductive / liquid-metal surface with sky-dome reflections.
type PBRSpec struct {
	Mode        int     `json:"mode,omitempty"`
	Roughness   float64 `json:"roughness,omitempty"`    // 0.16..0.78 (floored in shading >= 0.14)
	Metallic    float64 `json:"metallic,omitempty"`     // 0.0..1.0
	Shadow      float64 `json:"shadow,omitempty"`       // 0.20..0.78 cast shadow opacity
	AO          float64 `json:"ao,omitempty"`           // 0.15..0.65 crevice occlusion
	SSS         float64 `json:"sss,omitempty"`          // 0.08..0.55 translucent subsurface scatter
	HeightScale float64 `json:"height_scale,omitempty"` // 0.6..2.2 world relief scale
	SunElev     float64 `json:"sun_elev,omitempty"`     // 0.22..1.10 rad solar altitude
}

// SplatSpec decouples surface albedo and roughness from height alone by mixing
// sediment, mossy crevices, exposed cliff rock, or oxidized metal patina based on
// surface slope, curvature, and altitude.
//
//	Mode 1: natural terrain/mineral biome splatting (valleys vs cliff vs alpine peak).
//	Mode 2: patina / verdigris crevice tarnish + polished worn ridge metal.
type SplatSpec struct {
	Mode          int     `json:"mode,omitempty"`
	SlopeWeight   float64 `json:"slope_weight,omitempty"`   // 0.2..0.9 cliff exposure
	ConcaveWeight float64 `json:"concave_weight,omitempty"` // 0.2..0.9 crevice/sediment weight
	AltWeight     float64 `json:"alt_weight,omitempty"`     // 0.1..0.8 altitude fade
	Sharpness     float64 `json:"sharpness,omitempty"`      // 1.2..4.5 transition hardness
	RoughContrast float64 `json:"rough_contrast,omitempty"` // -0.45..0.45 differential roughness
	TintShift     float64 `json:"tint_shift,omitempty"`     // -0.35..0.35 hue/tint excursion
}

// RefractSpec overlays a refractive water surface or translucent crystal layer
// above the underlying structure with Beer-Lambert absorption and Jacobian caustics.
//
//	Mode 1: submerged clear water / lagoon filling low basins + shoreline meniscus.
//	Mode 2: sculpted crystal / thick glass pane refracting across the whole tile.
type RefractSpec struct {
	Mode      int     `json:"mode,omitempty"`
	IOR       float64 `json:"ior,omitempty"`        // 1.25..1.65 refractive index
	Depth     float64 `json:"depth,omitempty"`      // 0.20..0.85 shoreline/water level
	Caustics  float64 `json:"caustics,omitempty"`   // 0.15..0.60 caustic web intensity
	Absorb    float64 `json:"absorb,omitempty"`     // 0.25..1.20 Beer-Lambert optical absorption
	WaveScale float64 `json:"wave_scale,omitempty"` // 3.0..8.5 wave spatial frequency
	TintHue   float64 `json:"tint_hue,omitempty"`   // 0..1 absorption chroma tint
}

// OpticsSpec configures physical camera post-processing in linear HDR space:
// ACES filmic tone mapping, height-driven macro Bokeh DoF, chromatic dispersion,
// and optical vignette.
type OpticsSpec struct {
	Mode       int     `json:"mode,omitempty"`
	Exposure   float64 `json:"exposure,omitempty"`   // 0.88..1.28 filmic gain
	DoF        float64 `json:"dof,omitempty"`        // 0.0..0.55 aperture blur strength
	FocusDepth float64 `json:"focus_depth,omitempty"` // 0.20..0.80 focal height plane
	Dispersion float64 `json:"dispersion,omitempty"` // 0.0..0.42 RGB prism fringing
	Vignette   float64 `json:"vignette,omitempty"`   // 0.05..0.28 optical corner falloff
}

// needsPhotoreal reports whether cfg requires the linear HDR / PBR / optical
// shading pipeline instead of the v7 colorizer.
func (cfg Genome) needsPhotoreal() bool {
	return (cfg.RenderVersion >= 8 && (cfg.PBR.Mode > 0 || cfg.Splat.Mode > 0 ||
		cfg.Refract.Mode > 0 || cfg.Optics.Mode > 0 || cfg.Vol.Mode > 0)) ||
		cfg.motionWaves > 0
}

func randomErosion(rng *rand.Rand) ErosionSpec {
	return ErosionSpec{
		Mode:     1 + rng.Intn(2),
		Steps:    8 + rng.Intn(13), // 8..20
		Strength: 0.30 + rng.Float64()*0.60,
		Talus:    0.35 + rng.Float64()*0.50,
		Mix:      0.35 + rng.Float64()*0.40,
	}
}

func randomVol(rng *rand.Rand) VolSpec {
	return VolSpec{
		Mode:       1 + rng.Intn(2),
		Density:    0.75 + rng.Float64()*1.50,
		Anisotropy: 0.30 + rng.Float64()*0.42,
		Steps:      6 + rng.Intn(5), // 6..10
		SunElev:    0.22 + rng.Float64()*0.75,
		Mix:        0.30 + rng.Float64()*0.40,
	}
}

func randomTuring(rng *rand.Rand) TuringSpec {
	return TuringSpec{
		Mode:    1 + rng.Intn(2),
		Scales:  2 + rng.Intn(2), // 2..3
		Radius:  5.5 + rng.Float64()*9.5,
		Sharpen: 1.0 + rng.Float64()*1.0,
		Steps:   4 + rng.Intn(5), // 4..8
		Mix:     0.28 + rng.Float64()*0.34,
	}
}

func randomFrac(rng *rand.Rand) FracSpec {
	return FracSpec{
		Mode:    1 + rng.Intn(2),
		Density: 3.5 + rng.Float64()*6.0,
		Subdiv:  0.20 + rng.Float64()*0.50,
		Lip:     0.20 + rng.Float64()*0.50,
		Width:   0.05 + rng.Float64()*0.08,
		Mix:     0.28 + rng.Float64()*0.34,
	}
}

func randomWave(rng *rand.Rand) WaveSpec {
	return WaveSpec{
		Mode:       1 + rng.Intn(2),
		Sources:    2 + rng.Intn(4), // 2..5
		Wavelength: 4.5 + rng.Float64()*6.5,
		Sharpness:  0.25 + rng.Float64()*0.55,
		Mix:        0.22 + rng.Float64()*0.30,
	}
}

func randomPBR(rng *rand.Rand) PBRSpec {
	mode := 1
	metallic := rng.Float64() * 0.12
	rough := 0.22 + rng.Float64()*0.50
	if rng.Float64() < 0.26 {
		mode = 2
		metallic = 0.65 + rng.Float64()*0.32
		rough = 0.16 + rng.Float64()*0.32
	}
	return PBRSpec{
		Mode:        mode,
		Roughness:   rough,
		Metallic:    metallic,
		Shadow:      0.28 + rng.Float64()*0.45,
		AO:          0.20 + rng.Float64()*0.40,
		SSS:         0.10 + rng.Float64()*0.38,
		HeightScale: 0.75 + rng.Float64()*1.25,
		SunElev:     0.26 + rng.Float64()*0.72,
	}
}

func randomSplat(rng *rand.Rand) SplatSpec {
	return SplatSpec{
		Mode:          1 + rng.Intn(2),
		SlopeWeight:   0.25 + rng.Float64()*0.60,
		ConcaveWeight: 0.25 + rng.Float64()*0.60,
		AltWeight:     0.15 + rng.Float64()*0.55,
		Sharpness:     1.4 + rng.Float64()*2.6,
		RoughContrast: rng.Float64()*0.7 - 0.35,
		TintShift:     rng.Float64()*0.56 - 0.28,
	}
}

func randomRefract(rng *rand.Rand) RefractSpec {
	return RefractSpec{
		Mode:      1 + rng.Intn(2),
		IOR:       1.28 + rng.Float64()*0.32,
		Depth:     0.28 + rng.Float64()*0.45,
		Caustics:  0.20 + rng.Float64()*0.36,
		Absorb:    0.35 + rng.Float64()*0.75,
		WaveScale: 3.5 + rng.Float64()*4.5,
		TintHue:   rng.Float64(),
	}
}

func randomOptics(rng *rand.Rand) OpticsSpec {
	dof := 0.0
	if rng.Float64() < 0.55 {
		dof = 0.12 + rng.Float64()*0.36
	}
	disp := 0.0
	if rng.Float64() < 0.45 {
		disp = 0.08 + rng.Float64()*0.26
	}
	return OpticsSpec{
		Mode:       1,
		Exposure:   0.92 + rng.Float64()*0.30,
		DoF:        dof,
		FocusDepth: 0.25 + rng.Float64()*0.50,
		Dispersion: disp,
		Vignette:   0.06 + rng.Float64()*0.18,
	}
}

// rollExperimentalFeatures seeds RenderVersion 8+ capabilities on a freshly
// created genome using an independent seed stream so base genome draws remain
// consistent and fresh populations span both classic and photoreal worlds.
func rollExperimentalFeatures(g *Genome) {
	rng := rand.New(rand.NewSource(g.Seed ^ 0x4E502B8A19D73C65))
	if rng.Float64() < 0.18 {
		g.Erosion = randomErosion(rng)
	}
	if g.RD.Mode == 0 && rng.Float64() < 0.14 {
		g.Turing = randomTuring(rng)
	}
	if g.RD.Mode == 0 && g.Turing.Mode == 0 && rng.Float64() < 0.14 {
		g.Vol = randomVol(rng)
	}
	if rng.Float64() < 0.14 {
		g.Frac = randomFrac(rng)
	}
	if rng.Float64() < 0.14 {
		g.Wave = randomWave(rng)
	}
	if rng.Float64() < 0.30 {
		g.PBR = randomPBR(rng)
	}
	if (g.PBR.Mode > 0 && rng.Float64() < 0.48) || rng.Float64() < 0.10 {
		g.Splat = randomSplat(rng)
	}
	if rng.Float64() < 0.16 {
		g.Refract = randomRefract(rng)
	}
	if (g.PBR.Mode > 0 || g.Refract.Mode > 0) && rng.Float64() < 0.55 || rng.Float64() < 0.15 {
		g.Optics = randomOptics(rng)
	}
}

// breedExperimentalGenes mutates and occasionally swaps the RenderVersion 8+
// specs inside breedGenome while leaving strength=0 pure crossover untouched.
func breedExperimentalGenes(child *Genome, rng *rand.Rand, strength float64, chance func(float64) bool, jitter func(float64, float64) float64) {
	if e := &child.Erosion; e.Mode > 0 {
		e.Strength = clampF(jitter(e.Strength, 0.12), 0.20, 0.95)
		e.Talus = clampF(jitter(e.Talus, 0.10), 0.15, 0.95)
		e.Mix = clampF(jitter(e.Mix, 0.08), 0.15, 0.85)
		if chance(0.08) {
			e.Steps = clampi(e.Steps+2*(1-2*rng.Intn(2)), 6, 24)
		}
		if chance(0.06) {
			e.Mode = 3 - e.Mode
		}
	}
	if chance(0.05) {
		if child.Erosion.Mode == 0 {
			child.Erosion = randomErosion(rng)
		} else {
			child.Erosion.Mode = 0
		}
	}

	if v := &child.Vol; v.Mode > 0 {
		v.Density = clampF(jitter(v.Density, 0.25), 0.45, 2.6)
		v.Anisotropy = clampF(jitter(v.Anisotropy, 0.08), 0.15, 0.80)
		v.SunElev = clampF(jitter(v.SunElev, 0.10), 0.15, 1.20)
		v.Mix = clampF(jitter(v.Mix, 0.08), 0.15, 0.80)
		if chance(0.08) {
			v.Steps = clampi(v.Steps+1-2*rng.Intn(2), 5, 11)
		}
		if chance(0.06) {
			v.Mode = 3 - v.Mode
		}
	}
	if chance(0.04) {
		if child.Vol.Mode == 0 {
			child.Vol = randomVol(rng)
		} else {
			child.Vol.Mode = 0
		}
	}

	if t := &child.Turing; t.Mode > 0 {
		t.Radius = clampF(jitter(t.Radius, 1.4), 4.0, 18.0)
		t.Sharpen = clampF(jitter(t.Sharpen, 0.18), 0.8, 2.4)
		t.Mix = clampF(jitter(t.Mix, 0.08), 0.15, 0.72)
		if chance(0.08) {
			t.Steps = clampi(t.Steps+1-2*rng.Intn(2), 3, 10)
		}
		if chance(0.06) {
			t.Mode = 3 - t.Mode
		}
	}
	if chance(0.04) {
		if child.Turing.Mode == 0 {
			child.Turing = randomTuring(rng)
		} else {
			child.Turing.Mode = 0
		}
	}

	if f := &child.Frac; f.Mode > 0 {
		f.Density = clampF(jitter(f.Density, 0.9), 2.5, 12.0)
		f.Subdiv = clampF(jitter(f.Subdiv, 0.10), 0.05, 0.85)
		f.Lip = clampF(jitter(f.Lip, 0.10), 0.10, 0.85)
		f.Width = clampF(jitter(f.Width, 0.015), 0.04, 0.16)
		f.Mix = clampF(jitter(f.Mix, 0.08), 0.15, 0.72)
		if chance(0.06) {
			f.Mode = 3 - f.Mode
		}
	}
	if chance(0.04) {
		if child.Frac.Mode == 0 {
			child.Frac = randomFrac(rng)
		} else {
			child.Frac.Mode = 0
		}
	}

	if wv := &child.Wave; wv.Mode > 0 {
		wv.Wavelength = clampF(jitter(wv.Wavelength, 1.0), 3.0, 14.0)
		wv.Sharpness = clampF(jitter(wv.Sharpness, 0.10), 0.10, 0.90)
		wv.Mix = clampF(jitter(wv.Mix, 0.07), 0.12, 0.65)
		if chance(0.06) {
			wv.Mode = 3 - wv.Mode
		}
	}
	if chance(0.04) {
		if child.Wave.Mode == 0 {
			child.Wave = randomWave(rng)
		} else {
			child.Wave.Mode = 0
		}
	}

	if p := &child.PBR; p.Mode > 0 {
		p.Roughness = clampF(jitter(p.Roughness, 0.08), 0.16, 0.88)
		p.Metallic = clampF(jitter(p.Metallic, 0.10), 0.0, 1.0)
		p.Shadow = clampF(jitter(p.Shadow, 0.09), 0.10, 0.85)
		p.AO = clampF(jitter(p.AO, 0.08), 0.10, 0.75)
		p.SSS = clampF(jitter(p.SSS, 0.08), 0.0, 0.65)
		p.HeightScale = clampF(jitter(p.HeightScale, 0.22), 0.5, 2.4)
		p.SunElev = clampF(jitter(p.SunElev, 0.10), 0.18, 1.20)
		if chance(0.06) {
			p.Mode = 3 - p.Mode
		}
	}
	if chance(0.05) {
		if child.PBR.Mode == 0 {
			child.PBR = randomPBR(rng)
		} else {
			child.PBR.Mode = 0
		}
	}

	if sp := &child.Splat; sp.Mode > 0 {
		sp.SlopeWeight = clampF(jitter(sp.SlopeWeight, 0.12), 0.1, 0.95)
		sp.ConcaveWeight = clampF(jitter(sp.ConcaveWeight, 0.12), 0.1, 0.95)
		sp.AltWeight = clampF(jitter(sp.AltWeight, 0.10), 0.05, 0.85)
		sp.Sharpness = clampF(jitter(sp.Sharpness, 0.4), 1.0, 5.0)
		sp.RoughContrast = clampF(jitter(sp.RoughContrast, 0.10), -0.5, 0.5)
		sp.TintShift = clampF(jitter(sp.TintShift, 0.08), -0.4, 0.4)
		if chance(0.06) {
			sp.Mode = 3 - sp.Mode
		}
	}
	if chance(0.05) {
		if child.Splat.Mode == 0 {
			child.Splat = randomSplat(rng)
		} else {
			child.Splat.Mode = 0
		}
	}

	if rf := &child.Refract; rf.Mode > 0 {
		rf.IOR = clampF(jitter(rf.IOR, 0.06), 1.15, 1.75)
		rf.Depth = clampF(jitter(rf.Depth, 0.09), 0.15, 0.90)
		rf.Caustics = clampF(jitter(rf.Caustics, 0.08), 0.05, 0.70)
		rf.Absorb = clampF(jitter(rf.Absorb, 0.14), 0.15, 1.40)
		rf.WaveScale = clampF(jitter(rf.WaveScale, 0.7), 2.5, 9.5)
		rf.TintHue = frac(jitter(rf.TintHue, 0.06) + 2.0)
		if chance(0.06) {
			rf.Mode = 3 - rf.Mode
		}
	}
	if chance(0.04) {
		if child.Refract.Mode == 0 {
			child.Refract = randomRefract(rng)
		} else {
			child.Refract.Mode = 0
		}
	}

	if op := &child.Optics; op.Mode > 0 {
		op.Exposure = clampF(jitter(op.Exposure, 0.07), 0.80, 1.38)
		op.DoF = clampF(jitter(op.DoF, 0.08), 0.0, 0.60)
		op.FocusDepth = clampF(jitter(op.FocusDepth, 0.10), 0.15, 0.85)
		op.Dispersion = clampF(jitter(op.Dispersion, 0.06), 0.0, 0.45)
		op.Vignette = clampF(jitter(op.Vignette, 0.04), 0.0, 0.35)
	}
	if chance(0.05) {
		if child.Optics.Mode == 0 {
			child.Optics = randomOptics(rng)
		} else {
			child.Optics.Mode = 0
		}
	}
}

func morphExperimentalGenes(g Genome, w func(int) float64) Genome {
	if g.Erosion.Mode > 0 {
		g.Erosion.Mix = clampF(g.Erosion.Mix+0.04*w(19), 0.15, 0.85)
	}
	if g.Vol.Mode > 0 {
		g.Vol.Density = clampF(g.Vol.Density*(1+0.08*w(20)), 0.4, 2.6)
		g.Vol.SunElev = clampF(g.Vol.SunElev+0.05*w(21), 0.14, 1.25)
	}
	if g.Turing.Mode > 0 {
		g.Turing.Sharpen = clampF(g.Turing.Sharpen*(1+0.06*w(22)), 0.8, 2.5)
		g.Turing.Mix = clampF(g.Turing.Mix+0.04*w(23), 0.15, 0.75)
	}
	if g.Frac.Mode > 0 {
		g.Frac.Lip = clampF(g.Frac.Lip+0.05*w(24), 0.10, 0.85)
		g.Frac.Mix = clampF(g.Frac.Mix+0.04*w(25), 0.15, 0.75)
	}
	if g.Wave.Mode > 0 {
		g.Wave.Sharpness = clampF(g.Wave.Sharpness+0.05*w(26), 0.10, 0.92)
		g.Wave.Mix = clampF(g.Wave.Mix+0.04*w(27), 0.12, 0.65)
	}
	if g.PBR.Mode > 0 {
		g.PBR.Roughness = clampF(g.PBR.Roughness+0.03*w(28), 0.15, 0.88)
		g.PBR.SunElev = clampF(g.PBR.SunElev+0.05*w(29), 0.16, 1.25)
	}
	if g.Splat.Mode > 0 {
		g.Splat.TintShift = clampF(g.Splat.TintShift+0.04*w(30), -0.4, 0.4)
	}
	if g.Refract.Mode > 0 {
		g.Refract.Depth = clampF(g.Refract.Depth+0.035*w(31), 0.15, 0.90)
		g.Refract.Caustics = clampF(g.Refract.Caustics+0.03*w(32), 0.05, 0.70)
	}
	if g.Optics.Mode > 0 {
		g.Optics.FocusDepth = clampF(g.Optics.FocusDepth+0.06*w(33), 0.15, 0.85)
	}
	return g
}

func interpolateExperimentalGenomes(out *Genome, ga, gb Genome, progress float64, l func(a, b float64) float64) {
	if ga.Erosion.Mode > 0 && gb.Erosion.Mode > 0 {
		out.Erosion.Strength = l(ga.Erosion.Strength, gb.Erosion.Strength)
		out.Erosion.Talus = l(ga.Erosion.Talus, gb.Erosion.Talus)
		out.Erosion.Mix = l(ga.Erosion.Mix, gb.Erosion.Mix)
	}
	if ga.Vol.Mode > 0 && gb.Vol.Mode > 0 {
		out.Vol.Density = l(ga.Vol.Density, gb.Vol.Density)
		out.Vol.Anisotropy = l(ga.Vol.Anisotropy, gb.Vol.Anisotropy)
		out.Vol.SunElev = l(ga.Vol.SunElev, gb.Vol.SunElev)
		out.Vol.Mix = l(ga.Vol.Mix, gb.Vol.Mix)
	}
	if ga.Turing.Mode > 0 && gb.Turing.Mode > 0 {
		out.Turing.Radius = l(ga.Turing.Radius, gb.Turing.Radius)
		out.Turing.Sharpen = l(ga.Turing.Sharpen, gb.Turing.Sharpen)
		out.Turing.Mix = l(ga.Turing.Mix, gb.Turing.Mix)
	}
	if ga.Frac.Mode > 0 && gb.Frac.Mode > 0 {
		out.Frac.Density = l(ga.Frac.Density, gb.Frac.Density)
		out.Frac.Subdiv = l(ga.Frac.Subdiv, gb.Frac.Subdiv)
		out.Frac.Lip = l(ga.Frac.Lip, gb.Frac.Lip)
		out.Frac.Width = l(ga.Frac.Width, gb.Frac.Width)
		out.Frac.Mix = l(ga.Frac.Mix, gb.Frac.Mix)
	}
	if ga.Wave.Mode > 0 && gb.Wave.Mode > 0 {
		out.Wave.Wavelength = l(ga.Wave.Wavelength, gb.Wave.Wavelength)
		out.Wave.Sharpness = l(ga.Wave.Sharpness, gb.Wave.Sharpness)
		out.Wave.Mix = l(ga.Wave.Mix, gb.Wave.Mix)
	}
	if ga.PBR.Mode > 0 && gb.PBR.Mode > 0 {
		out.PBR.Roughness = l(ga.PBR.Roughness, gb.PBR.Roughness)
		out.PBR.Metallic = l(ga.PBR.Metallic, gb.PBR.Metallic)
		out.PBR.Shadow = l(ga.PBR.Shadow, gb.PBR.Shadow)
		out.PBR.AO = l(ga.PBR.AO, gb.PBR.AO)
		out.PBR.SSS = l(ga.PBR.SSS, gb.PBR.SSS)
		out.PBR.HeightScale = l(ga.PBR.HeightScale, gb.PBR.HeightScale)
		out.PBR.SunElev = l(ga.PBR.SunElev, gb.PBR.SunElev)
	}
	if ga.Splat.Mode > 0 && gb.Splat.Mode > 0 {
		out.Splat.SlopeWeight = l(ga.Splat.SlopeWeight, gb.Splat.SlopeWeight)
		out.Splat.ConcaveWeight = l(ga.Splat.ConcaveWeight, gb.Splat.ConcaveWeight)
		out.Splat.AltWeight = l(ga.Splat.AltWeight, gb.Splat.AltWeight)
		out.Splat.Sharpness = l(ga.Splat.Sharpness, gb.Splat.Sharpness)
		out.Splat.RoughContrast = l(ga.Splat.RoughContrast, gb.Splat.RoughContrast)
		out.Splat.TintShift = l(ga.Splat.TintShift, gb.Splat.TintShift)
	}
	if ga.Refract.Mode > 0 && gb.Refract.Mode > 0 {
		out.Refract.IOR = l(ga.Refract.IOR, gb.Refract.IOR)
		out.Refract.Depth = l(ga.Refract.Depth, gb.Refract.Depth)
		out.Refract.Caustics = l(ga.Refract.Caustics, gb.Refract.Caustics)
		out.Refract.Absorb = l(ga.Refract.Absorb, gb.Refract.Absorb)
		out.Refract.WaveScale = l(ga.Refract.WaveScale, gb.Refract.WaveScale)
		out.Refract.TintHue = lerpPhase(ga.Refract.TintHue, gb.Refract.TintHue, progress)
	}
	if ga.Optics.Mode > 0 && gb.Optics.Mode > 0 {
		out.Optics.Exposure = l(ga.Optics.Exposure, gb.Optics.Exposure)
		out.Optics.DoF = l(ga.Optics.DoF, gb.Optics.DoF)
		out.Optics.FocusDepth = l(ga.Optics.FocusDepth, gb.Optics.FocusDepth)
		out.Optics.Dispersion = l(ga.Optics.Dispersion, gb.Optics.Dispersion)
		out.Optics.Vignette = l(ga.Optics.Vignette, gb.Optics.Vignette)
	}
}

// ============================================================================
// WORLD ARCHETYPES & EVOLUTION GENE-GROUP LOCKS (A6)
// ============================================================================

func validArchetype(a string) bool {
	switch a {
	case "", "mixed", "terrain", "submerged", "clouds", "bio", "metal":
		return true
	}
	return false
}

func validLockMode(m string) bool {
	switch m {
	case "", "none", "lock_geometry", "lock_style", "lock_palette":
		return true
	}
	return false
}

func setArchetypeAnchors(g *Genome, stops [5][3]float64, count int) {
	g.PaletteMode = 1
	g.AnchorCount = count
	g.AnchorColors = stops
}

// applyArchetype biases a fresh genome toward one of the curated physical
// aesthetics before applyFeatures strips any user-disabled modules.
func applyArchetype(g *Genome, rng *rand.Rand, archetype string) {
	if archetype == "" || archetype == "mixed" {
		return
	}
	// Reset experimental toggles before configuring the archetype cleanly.
	g.Erosion, g.Vol, g.Turing = ErosionSpec{}, VolSpec{}, TuringSpec{}
	g.Frac, g.Wave = FracSpec{}, WaveSpec{}
	g.PBR, g.Splat, g.Refract, g.Optics = PBRSpec{}, SplatSpec{}, RefractSpec{}, OpticsSpec{}
	g.RD = RDSpec{}

	switch archetype {
	case "terrain":
		g.Exponent = 2.0 + rng.Float64()*0.9
		g.DomainWarp = 0.08 + rng.Float64()*0.18
		g.WarpScale = 2.0 + rng.Float64()*3.0
		g.Erosion = randomErosion(rng)
		g.Erosion.Mix = 0.50 + rng.Float64()*0.25
		g.PBR = randomPBR(rng)
		g.PBR.Mode = 1
		g.PBR.Metallic = 0.04
		g.PBR.Roughness = 0.42 + rng.Float64()*0.32
		g.PBR.Shadow = 0.48 + rng.Float64()*0.25
		g.PBR.HeightScale = 1.2 + rng.Float64()*0.8
		g.Splat = randomSplat(rng)
		g.Splat.Mode = 1
		g.Optics = randomOptics(rng)
		g.Optics.DoF *= 0.4
		switch rng.Intn(3) {
		case 0: // Alpine stone & snow
			setArchetypeAnchors(g, [5][3]float64{{0.12, 0.16, 0.11}, {0.34, 0.30, 0.24}, {0.48, 0.47, 0.45}, {0.72, 0.74, 0.76}, {0.95, 0.96, 0.98}}, 5)
		case 1: // Canyon sandstone & basalt
			setArchetypeAnchors(g, [5][3]float64{{0.14, 0.11, 0.10}, {0.52, 0.24, 0.15}, {0.76, 0.44, 0.24}, {0.88, 0.68, 0.44}, {0.96, 0.88, 0.72}}, 5)
		default: // Volcanic obsidian & lichen
			setArchetypeAnchors(g, [5][3]float64{{0.08, 0.09, 0.11}, {0.22, 0.28, 0.20}, {0.42, 0.48, 0.32}, {0.74, 0.40, 0.16}, {}}, 4)
		}

	case "submerged":
		g.Exponent = 2.1 + rng.Float64()*1.0
		g.DomainWarp = 0.08 + rng.Float64()*0.18
		g.Wave = randomWave(rng)
		g.Refract = randomRefract(rng)
		g.Refract.Mode = 1
		if rng.Float64() < 0.3 {
			g.Refract.Mode = 2
		}
		g.Refract.Caustics = 0.32 + rng.Float64()*0.24
		g.PBR = randomPBR(rng)
		g.PBR.Mode = 1
		g.PBR.Roughness = 0.16 + rng.Float64()*0.18
		g.PBR.SSS = 0.24 + rng.Float64()*0.25
		g.Optics = randomOptics(rng)
		setArchetypeAnchors(g, [5][3]float64{{0.03, 0.12, 0.22}, {0.06, 0.34, 0.46}, {0.16, 0.62, 0.66}, {0.68, 0.76, 0.64}, {0.92, 0.88, 0.74}}, 5)

	case "clouds":
		g.Exponent = 2.4 + rng.Float64()*1.0
		g.BandLimit = 0.32 + rng.Float64()*0.30
		g.DomainWarp = 0.14 + rng.Float64()*0.20
		g.Transform = 0
		g.Curl = randomCurl(rng)
		g.Vol = randomVol(rng)
		g.Vol.Mix = 0.45 + rng.Float64()*0.25
		g.Optics = randomOptics(rng)
		g.Optics.DoF = 0
		if g.Vol.Mode == 1 {
			setArchetypeAnchors(g, [5][3]float64{{0.12, 0.22, 0.42}, {0.32, 0.46, 0.66}, {0.68, 0.76, 0.86}, {0.96, 0.90, 0.82}, {}}, 4)
		} else {
			setArchetypeAnchors(g, [5][3]float64{{0.04, 0.03, 0.08}, {0.22, 0.09, 0.36}, {0.62, 0.22, 0.42}, {0.92, 0.56, 0.30}, {0.98, 0.90, 0.76}}, 5)
		}

	case "bio":
		if rng.Float64() < 0.6 {
			g.Turing = randomTuring(rng)
			g.Turing.Mix = 0.40 + rng.Float64()*0.22
		} else {
			g.Frac = randomFrac(rng)
			g.Frac.Mode = 2
			g.Frac.Mix = 0.38 + rng.Float64()*0.24
		}
		g.PBR = randomPBR(rng)
		g.PBR.Mode = 1
		g.PBR.Roughness = 0.22 + rng.Float64()*0.24
		g.PBR.SSS = 0.36 + rng.Float64()*0.18
		g.Optics = randomOptics(rng)
		g.Optics.DoF = 0.24 + rng.Float64()*0.24
		g.Optics.FocusDepth = 0.35 + rng.Float64()*0.30
		if rng.Float64() < 0.4 {
			g.Irid = randomIrid(rng)
		}

	case "metal":
		g.PBR = randomPBR(rng)
		g.PBR.Mode = 2
		g.PBR.Metallic = 0.75 + rng.Float64()*0.22
		g.PBR.Roughness = 0.16 + rng.Float64()*0.22
		g.PBR.HeightScale = 1.1 + rng.Float64()*0.8
		if rng.Float64() < 0.45 {
			g.Frac = randomFrac(rng)
			g.Frac.Mode = 1
		}
		if rng.Float64() < 0.5 {
			g.Splat = randomSplat(rng)
			g.Splat.Mode = 2
		}
		if rng.Float64() < 0.5 {
			g.Irid = randomIrid(rng)
			g.Irid.Mode = 2
		}
		if rng.Float64() < 0.35 {
			g.Refract = randomRefract(rng)
			g.Refract.Mode = 2
		}
		g.Optics = randomOptics(rng)
	}
}

// applyEvolutionLock enforces gene-group locks after breedGenome + applyFeatures
// so users can iterate lighting/materials with locked shapes or vice versa.
func applyEvolutionLock(child *Genome, parent Genome, lockMode string) {
	switch lockMode {
	case "lock_geometry":
		child.Seed, child.SeedB, child.SeedBlend = parent.Seed, parent.SeedB, parent.SeedBlend
		child.Exponent, child.BandLimit = parent.Exponent, parent.BandLimit
		child.AxisStretch, child.SpecRot = parent.AxisStretch, parent.SpecRot
		child.ExponentHi, child.BreakFreq = parent.ExponentHi, parent.BreakFreq
		child.SpikeCount, child.SpikeAmp = parent.SpikeCount, parent.SpikeAmp
		child.ConeAngle, child.ConeWidth = parent.ConeAngle, parent.ConeWidth
		child.Transform, child.TerraceLevels = parent.Transform, parent.TerraceLevels
		child.NormMode = parent.NormMode
		child.DomainWarp, child.WarpScale, child.WarpNest = parent.DomainWarp, parent.WarpScale, parent.WarpNest
		child.SymmetryFold, child.SymmetryMirror = parent.SymmetryFold, parent.SymmetryMirror
		child.Layer = parent.Layer
		child.Cell = parent.Cell
		child.Lic = parent.Lic
		child.RD = parent.RD
		child.Curl = parent.Curl
		child.Erosion = parent.Erosion
		child.Turing = parent.Turing
		child.Frac = parent.Frac
		child.Wave = parent.Wave
		child.LumaRef, child.LumaW, child.LumaH = parent.LumaRef, parent.LumaW, parent.LumaH
		child.PhaseMix, child.PhaseJitter = parent.PhaseMix, parent.PhaseJitter
		child.Zoom, child.Rot, child.FlipX, child.FlipY = parent.Zoom, parent.Rot, parent.FlipX, parent.FlipY
		child.CenterX, child.CenterY = parent.CenterX, parent.CenterY
		child.Structure, child.Warp = parent.Structure, parent.Warp

	case "lock_style":
		child.Gamma = parent.Gamma
		child.Colorfulness = parent.Colorfulness
		child.ChromaStrength = parent.ChromaStrength
		child.ReliefAngle, child.ReliefStrength = parent.ReliefAngle, parent.ReliefStrength
		child.PalA, child.PalB, child.PalC, child.PalD = parent.PalA, parent.PalB, parent.PalC, parent.PalD
		child.PaletteMode = parent.PaletteMode
		child.AnchorCount = parent.AnchorCount
		child.AnchorColors = parent.AnchorColors
		child.Lch = parent.Lch
		child.Iso = parent.Iso
		child.Irid = parent.Irid
		child.PBR = parent.PBR
		child.Splat = parent.Splat
		child.Refract = parent.Refract
		child.Optics = parent.Optics
		child.Vol = parent.Vol

	case "lock_palette":
		child.Gamma = parent.Gamma
		child.Colorfulness = parent.Colorfulness
		child.PalA, child.PalB, child.PalC, child.PalD = parent.PalA, parent.PalB, parent.PalC, parent.PalD
		child.PaletteMode = parent.PaletteMode
		child.AnchorCount = parent.AnchorCount
		child.AnchorColors = parent.AnchorColors
		child.Lch = parent.Lch
	}
}

// smoothBlurRadius computes a tile-relative periodic box-blur radius clamped so
// small scout tiles and large 1024 tiles stay smooth without Nyquist grain.
func smoothBlurRadius(n int, per1024 float64) float64 {
	return math.Max(0.75, per1024*float64(n)/float64(fieldTile))
}

func lerp3Slice(a, b, t float64) float64 { return a + (b-a)*t }

func smoothClampUnit(v float64) float64 {
	return 0.5 + 0.5*math.Tanh(v)
}

func pow2Clamp(v float64) float64 {
	if v <= 0 {
		return 0
	}
	return v * v
}

func wrapMinDelta(d float64) float64 {
	d -= math.Round(d)
	return d
}

// hexSig ensures deterministic seed derivation helpers stay clean.
func hashFloat01(seed int64, a, b, c int) float64 {
	return cellHash(seed, a, b, c)
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func smoothStepRange(edge0, edge1, x float64) float64 {
	if edge1 <= edge0 {
		if x >= edge1 {
			return 1
		}
		return 0
	}
	return smoothstep01((x - edge0) / (edge1 - edge0))
}

// sinCosPi returns sin(2*pi*x) and cos(2*pi*x).
func sinCos2Pi(x float64) (float64, float64) {
	return math.Sincos(2 * math.Pi * x)
}

func expDecay(x float64) float64 {
	if x > 40 {
		return 0
	}
	return math.Exp(-x)
}

func sqDistWrap(dx, dy float64) float64 {
	dx -= math.Round(dx)
	dy -= math.Round(dy)
	return dx*dx + dy*dy
}

func minInt3(a, b, c int) int {
	return minInt(a, minInt(b, c))
}

func isExpGenActive(g Genome) bool {
	return g.Erosion.Mode > 0 || g.Vol.Mode > 0 || g.Turing.Mode > 0 || g.Frac.Mode > 0 || g.Wave.Mode > 0
}

func hasExpSeedExtras(g Genome) bool {
	return g.Erosion.Mode > 0 || g.Vol.Mode > 0 || g.Turing.Mode > 0 ||
		g.Frac.Mode > 0 || g.Wave.Mode > 0 || g.Refract.Mode > 0
}

func modesEqualExp(a, b Genome) bool {
	return a.Erosion.Mode == b.Erosion.Mode &&
		a.Vol.Mode == b.Vol.Mode &&
		a.Turing.Mode == b.Turing.Mode &&
		a.Frac.Mode == b.Frac.Mode &&
		a.Wave.Mode == b.Wave.Mode && (a.Wave.Mode == 0 || a.Wave.Sources == b.Wave.Sources) &&
		a.PBR.Mode == b.PBR.Mode &&
		a.Splat.Mode == b.Splat.Mode &&
		a.Refract.Mode == b.Refract.Mode &&
		a.Optics.Mode == b.Optics.Mode &&
		(a.Turing.Mode == 0 || (a.Turing.Scales == b.Turing.Scales && a.Turing.Steps == b.Turing.Steps))
}

func appendExpDiversity(f []float64, g Genome) []float64 {
	flags := []bool{
		g.Erosion.Mode > 0,
		g.Vol.Mode > 0,
		g.Turing.Mode > 0,
		g.Frac.Mode > 0,
		g.Wave.Mode > 0,
		g.PBR.Mode > 0,
		g.Splat.Mode > 0,
		g.Refract.Mode > 0,
		g.Optics.Mode > 0,
	}
	for _, on := range flags {
		if on {
			f = append(f, 0.35)
		} else {
			f = append(f, 0.0)
		}
	}
	return f
}
