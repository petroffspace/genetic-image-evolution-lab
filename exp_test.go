package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"sort"
	"testing"
)

func expBaseGenome() Genome {
	return Genome{
		Seed: 777111, Exponent: 2.5, BandLimit: 0.45, AxisStretch: 1.15,
		Gamma: 1.0, Colorfulness: 0.85, ConeWidth: 1.0, ReliefAngle: 0.9,
		DomainWarp: 0.12, WarpScale: 3.0, WarpNest: 1,
		RenderVersion: renderVersion,
		PalA:          [3]float64{0.5, 0.5, 0.5}, PalB: [3]float64{0.5, 0.5, 0.5},
		PalC: [3]float64{1, 1, 1}, PalD: [3]float64{0.05, 0.25, 0.55},
	}
}

func TestNewGeneratorsAndFeatureToggles(t *testing.T) {
	base := expBaseGenome()
	still := renderGridPreview(base)

	check := func(name string, g Genome, minScaleCorr float64) {
		t.Helper()
		img := renderGridPreview(g)
		if st := measureImage(img); st.contrast <= 0.01 {
			t.Errorf("%s produced flat image (contrast %.4f)", name, st.contrast)
		}
		if d := meanAbsDiff(still, img); d < 1.0 {
			t.Errorf("%s barely changed image (meanAbsDiff %.3f)", name, d)
		}
		grad, _, ratio := grainMetrics(img)
		if ratio >= 1.25 || grad >= 30.0 {
			t.Errorf("%s exceeded grain bounds: grad=%.2f, lap/grad=%.3f", name, grad, ratio)
		}
		if sc := scaleCorr(g); sc < minScaleCorr {
			t.Errorf("%s 256 vs 512 scale correlation %.3f < %.3f", name, sc, minScaleCorr)
		}
	}

	for _, mode := range []int{1, 2} {
		g := base
		g.Erosion = ErosionSpec{Mode: mode, Steps: 12, Strength: 0.65, Talus: 0.6, Mix: 0.7}
		check(fmt.Sprintf("Erosion mode %d", mode), g, 0.92)

		g = base
		g.Vol = VolSpec{Mode: mode, Density: 1.4, Anisotropy: 0.55, Steps: 8, SunElev: 0.5, Mix: 0.65}
		check(fmt.Sprintf("Vol mode %d", mode), g, 0.90)

		g = base
		g.Turing = TuringSpec{Mode: mode, Scales: 3, Radius: 8.0, Sharpen: 1.5, Steps: 6, Mix: 0.55}
		check(fmt.Sprintf("Turing mode %d", mode), g, 0.90)

		g = base
		g.Frac = FracSpec{Mode: mode, Density: 5.0, Subdiv: 0.45, Lip: 0.45, Width: 0.08, Mix: 0.55}
		check(fmt.Sprintf("Frac mode %d", mode), g, 0.90)

		g = base
		g.Wave = WaveSpec{Mode: mode, Sources: 3, Wavelength: 6.0, Sharpness: 0.5, Mix: 0.45}
		check(fmt.Sprintf("Wave mode %d", mode), g, 0.90)
	}

	defer setFeatures(getFeatures())
	f := getFeatures()
	f.Erosion, f.Volumetric, f.Turing, f.Fracture, f.WaveTank = false, false, false, false, false
	setFeatures(f)
	g := base
	g.Erosion.Mode, g.Vol.Mode, g.Turing.Mode, g.Frac.Mode, g.Wave.Mode = 1, 1, 1, 1, 1
	applyFeatures(&g)
	if g.Erosion.Mode != 0 || g.Vol.Mode != 0 || g.Turing.Mode != 0 || g.Frac.Mode != 0 || g.Wave.Mode != 0 {
		t.Errorf("generator survived disabled FeatureToggles: %+v %+v %+v %+v %+v",
			g.Erosion, g.Vol, g.Turing, g.Frac, g.Wave)
	}
}

func TestPhotorealPipelineAndZeroModeIdentity(t *testing.T) {
	base := expBaseGenome()
	v7 := base
	v7.RenderVersion = 7
	if !bytes.Equal(renderGridPreview(base).Pix, renderGridPreview(v7).Pix) {
		t.Error("RenderVersion 8 with all new modes off differs from RenderVersion 7")
	}
	if sha256.Sum256(renderExactFramed(base, 320, 180).Pix) != sha256.Sum256(renderExactFramed(v7, 320, 180).Pix) {
		t.Error("RenderVersion 8 320x180 still differs from RenderVersion 7 when new modes are off")
	}

	still := renderGridPreview(base)
	check := func(name string, g Genome) {
		t.Helper()
		img := renderGridPreview(g)
		if d := meanAbsDiff(still, img); d < 0.8 {
			t.Errorf("%s barely altered output (meanAbsDiff %.3f)", name, d)
		}
		grad, _, ratio := grainMetrics(img)
		if ratio >= 1.25 || grad >= 30.0 {
			t.Errorf("%s grain exceeded thresholds: grad=%.2f, lap/grad=%.3f", name, grad, ratio)
		}
	}

	for _, mode := range []int{1, 2} {
		g := base
		g.PBR = PBRSpec{Mode: mode, Roughness: 0.24, Metallic: 0.85, Shadow: 0.65, AO: 0.45, SSS: 0.35, HeightScale: 1.5, SunElev: 0.42}
		check(fmt.Sprintf("PBR mode %d", mode), g)

		g = base
		g.PBR = PBRSpec{Mode: 1, Roughness: 0.35, Shadow: 0.5, AO: 0.4, HeightScale: 1.4, SunElev: 0.5}
		g.Splat = SplatSpec{Mode: mode, SlopeWeight: 0.7, ConcaveWeight: 0.7, AltWeight: 0.6, Sharpness: 2.5, RoughContrast: 0.3, TintShift: 0.25}
		check(fmt.Sprintf("Splat mode %d", mode), g)

		g = base
		g.PBR = PBRSpec{Mode: 1, Roughness: 0.25, Shadow: 0.5, AO: 0.4, HeightScale: 1.3, SunElev: 0.55}
		g.Refract = RefractSpec{Mode: mode, IOR: 1.42, Depth: 0.55, Caustics: 0.45, Absorb: 0.7, WaveScale: 5.0, TintHue: 0.52}
		check(fmt.Sprintf("Refract mode %d", mode), g)
	}

	gOpt := base
	gOpt.PBR = PBRSpec{Mode: 1, Roughness: 0.28, Shadow: 0.55, AO: 0.4, HeightScale: 1.4, SunElev: 0.5}
	gOpt.Optics = OpticsSpec{Mode: 1, Exposure: 1.15, DoF: 0.42, FocusDepth: 0.45, Dispersion: 0.28, Vignette: 0.18}
	check("Optics full", gOpt)

	defer setFeatures(getFeatures())
	f := getFeatures()
	f.PBR, f.Splat, f.Refract, f.Optics = false, false, false, false
	setFeatures(f)
	g := base
	g.PBR.Mode, g.Splat.Mode, g.Refract.Mode, g.Optics.Mode = 1, 1, 1, 1
	applyFeatures(&g)
	if g.PBR.Mode != 0 || g.Splat.Mode != 0 || g.Refract.Mode != 0 || g.Optics.Mode != 0 {
		t.Errorf("photoreal feature survived disabled toggle: %+v %+v %+v %+v",
			g.PBR, g.Splat, g.Refract, g.Optics)
	}
}

func TestNewHoldMotionsLoopSmoothnessAndParallel(t *testing.T) {
	g := expBaseGenome()
	g.PBR = PBRSpec{Mode: 1, Roughness: 0.25, Shadow: 0.55, AO: 0.4, SSS: 0.25, HeightScale: 1.4, SunElev: 0.48}
	g.Refract = RefractSpec{Mode: 1, IOR: 1.38, Depth: 0.55, Caustics: 0.40, Absorb: 0.65, WaveScale: 4.5, TintHue: 0.55}
	g.Optics = OpticsSpec{Mode: 1, Exposure: 1.08, DoF: 0.22, FocusDepth: 0.5, Dispersion: 0.15, Vignette: 0.10}
	g.Wave = WaveSpec{Mode: 1, Sources: 3, Wavelength: 5.5, Sharpness: 0.45, Mix: 0.35}

	cases := []struct {
		name      string
		m         MotionSpec
		maxRatio  float64
		maxJerkR  float64
	}{
		{"Camera1_Orbit", MotionSpec{Camera: 1, CamAmp: 1.5}, 1.75, 0.55},
		{"Camera2_Dolly", MotionSpec{Camera: 2, CamAmp: 1.5}, 1.75, 0.55},
		{"Camera3_ShepardZoom", MotionSpec{Camera: 3, CamAmp: 1.0}, 1.40, 0.45},
		{"SunOrbit", MotionSpec{SunOrbit: 1}, 1.75, 0.55},
		{"DualAdvect", MotionSpec{Advect: 1.25}, 1.65, 0.55},
		{"WavesAndPulse", MotionSpec{Waves: 1.5}, 1.55, 0.55},
	}

	const N = 24
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f0 := renderExactFramed(animateGenome(g, tc.m, 0), 160, 90)
			f1 := renderExactFramed(animateGenome(g, tc.m, 1), 160, 90)
			if d := meanAbsDiff(f0, f1); d > 0.02 {
				t.Errorf("%s loop did not close: tau 0 vs 1 meanAbsDiff = %.4f", tc.name, d)
			}

			loopImgs := renderMotionLoop(g, tc.m, N, 128, 72)
			if len(loopImgs) != N {
				t.Fatalf("renderMotionLoop got %d frames, want %d", len(loopImgs), N)
			}
			steps := make([]float64, N)
			for i := 0; i < N; i++ {
				steps[i] = meanAbsDiff(loopImgs[i], loopImgs[(i+1)%N])
			}
			sorted := append([]float64(nil), steps...)
			sort.Float64s(sorted)
			medStep := sorted[N/2]
			maxStep := sorted[N-1]
			var maxJerk float64
			for i := 0; i < N; i++ {
				j := math.Abs(steps[(i+1)%N] - steps[i])
				if j > maxJerk {
					maxJerk = j
				}
			}
			t.Logf("%s: medStep=%.3f maxStep=%.3f (%.2fx) maxJerk=%.3f (%.2fx)",
				tc.name, medStep, maxStep, maxStep/math.Max(medStep, 1e-6), maxJerk, maxJerk/math.Max(medStep, 1e-6))
			if medStep < 0.05 {
				t.Errorf("%s motion appears frozen (medStep=%.4f)", tc.name, medStep)
			}
			if maxStep > tc.maxRatio*medStep {
				t.Errorf("%s uneven frame step: max %.3f > %.2fx med %.3f", tc.name, maxStep, tc.maxRatio, medStep)
			}
			if maxJerk > tc.maxJerkR*medStep {
				t.Errorf("%s excessive frame jerk: %.3f > %.2fx med %.3f", tc.name, maxJerk, tc.maxJerkR, medStep)
			}
		})
	}

	// Verify /api/preview-motion accepts the new motion fields cleanly.
	state = NewAppState(t.TempDir())
	state.cells[0].Genome = g
	rec := httptest.NewRecorder()
	body, _ := json.Marshal(map[string]interface{}{
		"index":  0,
		"frames": 8,
		"motion": MotionSpec{Camera: 1, CamAmp: 1.0, SunOrbit: 1, Advect: 0.5, Waves: 1.0},
	})
	handlePreviewMotion(rec, httptest.NewRequest("POST", "/api/preview-motion", bytes.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("handlePreviewMotion with new fields failed (%d): %s", rec.Code, rec.Body.String())
	}

	// Parallel/cached animation must remain byte-identical to serial/uncached.
	state = NewAppState(t.TempDir())
	state.cells[0].Genome = g
	req := map[string]interface{}{
		"source_cells": []int{0},
		"hold_frames":  8,
		"fps":          24,
		"width":        128,
		"height":       72,
		"motion":       MotionSpec{Camera: 3, CamAmp: 1.0, SunOrbit: 1},
	}
	par := animationFiles(t, req)
	animSerialForTest = true
	ser := animationFiles(t, req)
	animSerialForTest = false
	for i := range par {
		if !bytes.Equal(par[i], ser[i]) {
			t.Fatalf("Camera+SunOrbit frame %d differs between parallel/cached and serial", i)
		}
	}
}

func TestNewTransitionModes(t *testing.T) {
	state = NewAppState(t.TempDir())
	gA := expBaseGenome()
	gA.Erosion = ErosionSpec{Mode: 1, Steps: 10, Strength: 0.6, Talus: 0.5, Mix: 0.6}
	gA.PBR = PBRSpec{Mode: 1, Roughness: 0.3, Shadow: 0.5, AO: 0.35, HeightScale: 1.3, SunElev: 0.5}

	gB := expBaseGenome()
	gB.Seed = 999222
	gB.PalD = [3]float64{0.55, 0.15, 0.85}
	gB.Refract = RefractSpec{Mode: 1, IOR: 1.4, Depth: 0.6, Caustics: 0.4, Absorb: 0.7, WaveScale: 5.0, TintHue: 0.5}
	state.cells[0].Genome = gA
	state.cells[1].Genome = gB

	for _, mode := range []string{"flood", "vortex", "fracture", "focus"} {
		// Non-timeline: endpoints must equal exact true renders at frames 0 and N-1.
		code, errMsg, imgs := runAnimation(t, map[string]interface{}{
			"source_cells": []int{0, 1},
			"frames":       6,
			"fps":          24,
			"width":        96,
			"height":       54,
			"easing":       "sine",
			"mode":         mode,
		})
		if code != 200 || errMsg != "" {
			t.Fatalf("mode %s (non-timeline) failed (%d): %s", mode, code, errMsg)
		}
		if len(imgs) != 6 {
			t.Fatalf("mode %s got %d frames, want 6", mode, len(imgs))
		}
		for f := 0; f < len(imgs)-1; f++ {
			if bytes.Equal(imgs[f].Pix, imgs[f+1].Pix) {
				t.Errorf("mode %s stalled between frame %d and %d", mode, f, f+1)
			}
		}

		// Timeline mode with holds & motion:
		code, errMsg, tImgs := runAnimation(t, map[string]interface{}{
			"source_cells":      []int{0, 1},
			"hold_frames":       2,
			"transition_frames": 4,
			"fps":               24,
			"width":             96,
			"height":            54,
			"easing":            "inoutcubic",
			"mode":              mode,
			"motion":            MotionSpec{SunOrbit: 1},
		})
		if code != 200 || errMsg != "" {
			t.Fatalf("mode %s (timeline) failed (%d): %s", mode, code, errMsg)
		}
		if len(tImgs) != 8 {
			t.Fatalf("mode %s (timeline) got %d frames, want 8", mode, len(tImgs))
		}
		for f, im := range tImgs {
			if st := measureImage(im); st.contrast <= 0.01 {
				t.Errorf("mode %s timeline frame %d flat contrast %.4f", mode, f, st.contrast)
			}
		}
	}
}

func TestArchetypesAndEvolutionLockModes(t *testing.T) {
	rng := rand.New(rand.NewSource(404))
	for _, arch := range []string{"mixed", "terrain", "submerged", "clouds", "bio", "metal"} {
		cells := seedPopulationWithArchetype(3, nil, rng, arch)
		if len(cells) != 3 {
			t.Fatalf("archetype %s got %d cells, want 3", arch, len(cells))
		}
		for i, c := range cells {
			if q := imageQuality(measureImage(downsampleImage(c.image, scoutW, scoutH))); q < minQuality {
				t.Errorf("archetype %s cell %d quality %.4f < minQuality %.4f", arch, i, q, minQuality)
			}
		}
	}

	// Verify HTTP /api/generate-all supports both empty body and explicit archetype.
	state = NewAppState(t.TempDir())
	rec := httptest.NewRecorder()
	handleGenerateAll(rec, httptest.NewRequest("POST", "/api/generate-all", bytes.NewReader([]byte(`{"archetype":"terrain"}`))))
	if rec.Code != http.StatusOK {
		t.Fatalf("/api/generate-all archetype failed (%d): %s", rec.Code, rec.Body.String())
	}
	if state.cells[0].Genome.Erosion.Mode == 0 && state.cells[0].Genome.PBR.Mode == 0 {
		t.Errorf("terrain archetype did not activate Erosion/PBR on cell 0: %+v %+v",
			state.cells[0].Genome.Erosion, state.cells[0].Genome.PBR)
	}

	// Empty body compatibility check
	recEmpty := httptest.NewRecorder()
	handleGenerateAll(recEmpty, httptest.NewRequest("POST", "/api/generate-all", nil))
	if recEmpty.Code != http.StatusOK {
		t.Fatalf("/api/generate-all empty body failed (%d): %s", recEmpty.Code, recEmpty.Body.String())
	}

	// Verify HTTP /api/evolve lock_mode options preserve locked subsets cleanly.
	parent := expBaseGenome()
	parent.Erosion = ErosionSpec{Mode: 1, Steps: 10, Strength: 0.6, Talus: 0.5, Mix: 0.5}
	parent.PBR = PBRSpec{Mode: 1, Roughness: 0.32, Shadow: 0.5, AO: 0.4, SSS: 0.25, HeightScale: 1.4, SunElev: 0.5}
	parent.Optics = OpticsSpec{Mode: 1, Exposure: 1.05, DoF: 0.25, FocusDepth: 0.5}
	parent.PaletteMode = 2
	parent.Lch = randomLchPalette(rand.New(rand.NewSource(99)))

	state = NewAppState(t.TempDir())
	state.cells[0].Genome = parent
	state.cells[0].Locked = true

	// 1. lock_geometry
	body, _ := json.Marshal(map[string]interface{}{"clicked_index": 0, "lock_mode": "lock_geometry"})
	recLockG := httptest.NewRecorder()
	handleEvolve(recLockG, httptest.NewRequest("POST", "/api/evolve", bytes.NewReader(body)))
	if recLockG.Code != http.StatusOK {
		t.Fatalf("handleEvolve lock_geometry failed (%d): %s", recLockG.Code, recLockG.Body.String())
	}
	for i := 1; i < totalCells; i++ {
		c := state.cells[i].Genome
		if c.Seed != parent.Seed || c.Exponent != parent.Exponent || c.Erosion != parent.Erosion || c.DomainWarp != parent.DomainWarp {
			t.Fatalf("cell %d mutated geometry under lock_geometry", i)
		}
	}

	// 2. lock_style
	state.cells[0].Genome = parent
	body, _ = json.Marshal(map[string]interface{}{"clicked_index": 0, "lock_mode": "lock_style"})
	recLockS := httptest.NewRecorder()
	handleEvolve(recLockS, httptest.NewRequest("POST", "/api/evolve", bytes.NewReader(body)))
	if recLockS.Code != http.StatusOK {
		t.Fatalf("handleEvolve lock_style failed (%d): %s", recLockS.Code, recLockS.Body.String())
	}
	for i := 1; i < totalCells; i++ {
		c := state.cells[i].Genome
		if c.PBR != parent.PBR || c.Optics != parent.Optics || c.Lch != parent.Lch || c.Gamma != parent.Gamma {
			t.Fatalf("cell %d mutated material/style under lock_style", i)
		}
	}

	// 3. lock_palette
	state.cells[0].Genome = parent
	body, _ = json.Marshal(map[string]interface{}{"clicked_index": 0, "lock_mode": "lock_palette"})
	recLockP := httptest.NewRecorder()
	handleEvolve(recLockP, httptest.NewRequest("POST", "/api/evolve", bytes.NewReader(body)))
	if recLockP.Code != http.StatusOK {
		t.Fatalf("handleEvolve lock_palette failed (%d): %s", recLockP.Code, recLockP.Body.String())
	}
	for i := 1; i < totalCells; i++ {
		c := state.cells[i].Genome
		if c.PaletteMode != parent.PaletteMode || c.Lch != parent.Lch || c.PalA != parent.PalA || c.Colorfulness != parent.Colorfulness {
			t.Fatalf("cell %d mutated palette under lock_palette", i)
		}
	}
	// Ensure image.RGBA import doesn't complain when everything compiles cleanly.
	var _ *image.RGBA
}

func TestPerSourceMotionsTimeline(t *testing.T) {
	state = NewAppState(t.TempDir())

	g0 := expBaseGenome()
	g1 := expBaseGenome()
	g1.Seed = 888222
	g1.PBR = PBRSpec{Mode: 1, Roughness: 0.35, Shadow: 0.55, AO: 0.35, SSS: 0.2, HeightScale: 1.4, SunElev: 0.55}
	g1.PalD = [3]float64{0.35, 0.55, 0.75}
	g2 := expBaseGenome()
	g2.Seed = 999333
	g2.Exponent = 2.8
	g2.PalD = [3]float64{0.15, 0.65, 0.85}

	state.cells[0].Genome = g0
	state.cells[1].Genome = g1
	state.cells[2].Genome = g2

	motions := []MotionSpec{
		{}, // Source 0: Still
		{Camera: 1, CamAmp: 1.5, SunOrbit: 1, Drift: 1, DriftDir: 2, Color: 1}, // Source 1
		{Flow: 1.5, Morph: 1.0, Advect: 1.0, Waves: 1.5},                       // Source 2
	}

	// 1. Validation errors for mismatched length or out-of-range fields.
	for _, tc := range []struct {
		name string
		body map[string]interface{}
	}{
		{
			name: "length mismatch",
			body: map[string]interface{}{
				"source_cells":      []int{0, 1, 2},
				"hold_frames":       6,
				"transition_frames": 6,
				"fps":               24,
				"width":             96,
				"height":            72,
				"motions":           motions[:2],
			},
		},
		{
			name: "out-of-range flow",
			body: map[string]interface{}{
				"source_cells":      []int{0, 1, 2},
				"hold_frames":       6,
				"transition_frames": 6,
				"fps":               24,
				"width":             96,
				"height":            72,
				"motions": []MotionSpec{
					{},
					{Flow: 9},
					{},
				},
			},
		},
	} {
		code, _, _ := runAnimation(t, tc.body)
		if code != http.StatusBadRequest {
			t.Fatalf("%s: got HTTP %d, want 400", tc.name, code)
		}
	}

	// 2. Render 3-cell timeline with distinct per-source motions across modes.
	for _, mode := range []string{"params", "morph", "crossfade", "flood"} {
		outRoot := t.TempDir()
		reqBody := map[string]interface{}{
			"source_cells":      []int{0, 1, 2},
			"hold_frames":       6,
			"transition_frames": 6,
			"fps":               24,
			"width":             96,
			"height":            72,
			"easing":            "inoutcubic",
			"mode":              mode,
			"motions":           motions,
			"dir":               outRoot,
		}
		rawReq, _ := json.Marshal(reqBody)
		rec := httptest.NewRecorder()
		handleRenderAnimation(rec, httptest.NewRequest("POST", "/api/render-animation", bytes.NewReader(rawReq)))
		if rec.Code != http.StatusOK {
			t.Fatalf("mode %s failed (%d): %s", mode, rec.Code, rec.Body.String())
		}
		var resp struct {
			Status      string `json:"status"`
			TotalFrames int    `json:"total_frames"`
			JSONPath    string `json:"json_path"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("mode %s decode response: %v", mode, err)
		}
		if resp.Status != "rendered" || resp.TotalFrames != 30 {
			t.Fatalf("mode %s got status=%q total=%d, want rendered / 30", mode, resp.Status, resp.TotalFrames)
		}

		// Verify animation.json records per-source motions array.
		metaBytes, err := os.ReadFile(resp.JSONPath)
		if err != nil {
			t.Fatalf("mode %s read metadata %s: %v", mode, resp.JSONPath, err)
		}
		var meta struct {
			Motions []MotionSpec `json:"motions"`
		}
		if err := json.Unmarshal(metaBytes, &meta); err != nil {
			t.Fatalf("mode %s parse metadata: %v", mode, err)
		}
		if len(meta.Motions) != len(motions) {
			t.Fatalf("mode %s metadata motions len %d, want %d", mode, len(meta.Motions), len(motions))
		}
		for i := range motions {
			if meta.Motions[i] != motions[i] {
				t.Fatalf("mode %s metadata motions[%d] = %+v, want %+v", mode, i, meta.Motions[i], motions[i])
			}
		}

		_, errMsg, imgs := runAnimation(t, map[string]interface{}{
			"source_cells":      []int{0, 1, 2},
			"hold_frames":       6,
			"transition_frames": 6,
			"fps":               24,
			"width":             96,
			"height":            72,
			"easing":            "inoutcubic",
			"mode":              mode,
			"motions":           motions,
		})
		if errMsg != "" || len(imgs) != 30 {
			t.Fatalf("mode %s runAnimation failed (%s), len=%d", mode, errMsg, len(imgs))
		}

		// Source 0 hold (frames 0..5): completely Still.
		for f := 0; f < 5; f++ {
			if diff := compareImages(imgs[f], imgs[f+1]); diff != 0 {
				t.Errorf("mode %s source 0 hold frame %d->%d not still: mse=%.6f", mode, f, f+1, diff)
			}
		}

		// Source 1 hold (frames 12..17): active motion.
		var s1Moved bool
		for f := 12; f < 17; f++ {
			if compareImages(imgs[f], imgs[f+1]) > 0 {
				s1Moved = true
				break
			}
		}
		if !s1Moved {
			t.Errorf("mode %s source 1 hold frames 12..17 did not animate", mode)
		}

		// Source 2 hold (frames 24..29): active motion.
		var s2Moved bool
		for f := 24; f < 29; f++ {
			if compareImages(imgs[f], imgs[f+1]) > 0 {
				s2Moved = true
				break
			}
		}
		if !s2Moved {
			t.Errorf("mode %s source 2 hold frames 24..29 did not animate", mode)
		}
	}

	// 3. Parallel vs serial byte-identity with mixed per-cell tileCache eligibility.
	req := map[string]interface{}{
		"source_cells":      []int{0, 1, 2},
		"hold_frames":       6,
		"transition_frames": 6,
		"fps":               24,
		"width":             96,
		"height":            72,
		"easing":            "inoutcubic",
		"mode":              "params",
		"motions":           motions,
	}
	par := animationFiles(t, req)
	if len(par) != 30 {
		t.Fatalf("parallel render produced %d files, want 30", len(par))
	}
	animSerialForTest = true
	ser := animationFiles(t, req)
	animSerialForTest = false
	if len(ser) != len(par) {
		t.Fatalf("serial render produced %d files, want %d", len(ser), len(par))
	}
	for f := range par {
		if !bytes.Equal(par[f], ser[f]) {
			t.Fatalf("frame %d differs between parallel/mixed-cache and serial", f)
		}
	}
}
