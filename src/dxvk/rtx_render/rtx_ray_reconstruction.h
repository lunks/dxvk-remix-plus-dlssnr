/*
* Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

#include "rtx_dlss.h"

namespace dxvk {
  class NGXRayReconstructionContext;
  class DxvkPipelineManager;
  class DxvkRayReconstruction : public DxvkDLSS {
  public:
    enum class RayReconstructionParticleBufferMode : uint32_t {
      None,
      RayReconstructionUpscaling,
    };

    enum class RayReconstructionModel : uint32_t {
      CNN = 0,
      Transformer,
    };

    explicit DxvkRayReconstruction(DxvkDevice* device);

    bool supportsRayReconstruction() const;

    void prewarmShaders(DxvkPipelineManager& pipelineManager) const;

    void showRayReconstructionImguiSettings(bool showAdvancedSettings);

    RayReconstructionParticleBufferMode getParticleBufferMode();

    bool useParticleBuffer() {
      return getParticleBufferMode() != RayReconstructionParticleBufferMode::None;
    }

    void dispatch(
      Rc<RtxContext> ctx,
      DxvkBarrierSet& barriers,
      const Resources::RaytracingOutput& rtOutput,
      bool resetHistory = false,
      float frameTimeMilliseconds = 16.0f);

    void release();

    bool useRayReconstruction() const;
    bool denoiseSecondarySignalWithExternalDenoiser() const;

    void setSettings(const uint32_t displaySize[2], const DLSSProfile profile, uint32_t outRenderSize[2]);

    virtual void onDestroy();

    RTX_OPTION("rtx.rayreconstruction", RayReconstructionParticleBufferMode, particleBufferMode,
               RayReconstructionParticleBufferMode::RayReconstructionUpscaling,
               "Use a separate particle buffer to handle particles.\n");
    RTX_OPTION("rtx.rayreconstruction", bool, enableNRDForTraining, false, "Enable NRD. This option is only for training or debug purpose.\n");
    RTX_OPTION("rtx.rayreconstruction", PathTracerPreset, pathTracerPreset, PathTracerPreset::RayReconstruction, 
               "Path tracer preset to use when Ray Reconstruction is enabled.");
    RTX_OPTION("rtx.rayreconstruction", bool, useSpecularHitDistance, true, "Use specular hit distance to reduce ghosting.\n");
    RTX_OPTION("rtx.rayreconstruction", bool, preserveSettingsInNativeMode, false, "Preserve settings when switched to native mode, otherwise the default preset will be applied.\n");
    RTX_OPTION("rtx.rayreconstruction", bool, combineSpecularAlbedo, true, "Combine primary and secondary specular albedo to improve DLSS-RR reflection quality.\n");
    RTX_OPTION("rtx.rayreconstruction", bool, enableDetailEnhancement, true, "Enable detail enhancement filter to enhance normal map details.\n");
    RTX_OPTION("rtx.rayreconstruction", bool, demodulateRoughness, true, "Demodulate roughness to enhance roughness details.\n");
    RTX_OPTION("rtx.rayreconstruction", float, upscalerRoughnessDemodulationOffset, 1.5f, "Strength of upscaler roughness demodulation. Only used by DLSS-RR.");
    RTX_OPTION("rtx.rayreconstruction", float, upscalerRoughnessDemodulationMultiplier, 0.15f, "Multiplier of upscaler roughness demodulation to suppress noise. Only used by DLSS-RR.");
    RTX_OPTION("rtx.rayreconstruction", bool, demodulateAttenuation, true, "Demodulate attenuation to reduce ghosting when an object is behind textured translucent objects.\n");
    RTX_OPTION_ARGS("rtx.rayreconstruction", bool, preprocessSecondarySignal, true, "Denoise secondary signal before passing to DLSS-RR. This option improves reflection on translucent objects.\n",
                    args.environment = "RTX_RAY_RECONSTRUCTION_PREPROCESS_SECONDARY_SIGNAL");
    RTX_OPTION("rtx.rayreconstruction", bool, compositeVolumetricLight, true, "Composite volumetric light and then input the result to DLSS-RR, otherwise volumetric light is in a separate layer. Disabling it may introduce flickering artifacts.\n");
    RTX_OPTION_ARGS("rtx.rayreconstruction", RayReconstructionModel, model, RayReconstructionModel::Transformer, "Ray reconstruction model to use. 0: CNN, 1: Transformer (higher quality).",
                    args.environment = "RTX_RAY_RECONSTRUCTION_MODEL",
                    args.flags = RtxOptionFlags::UserSetting);
    // [nfs2se 0039] DLSS-RR gets pInAnimatedTextureMask: 1 on the pixels whose material changed this frame (an animated texture's next step). Default True; False passes nullptr (the A/B inside one DLL).
    RTX_OPTION("rtx.rayreconstruction", bool, enableAnimatedTextureMask, true, "Pass the animated-texture mask (pixels whose material changed this frame) to DLSS-RR so it down-weights their history.");
    // [nfs2se 0040] The specular hit distance DLSS-RR gets for a glossy primary surface whose sampled indirect lobe was DIFFUSE (the common case on dielectric paint): the distance along the mirror direction.
    RTX_OPTION("rtx.rayreconstruction", bool, writeReflectionHitDistance, true, "Write the specular hit distance for every glossy primary surface (perceptual roughness up to reflectionHitDistanceMaxRoughness), not only where the first sampled indirect lobe was specular: one mirror-direction ray per glossy pixel whose lobe was diffuse. DLSS-RR only.");
    RTX_OPTION("rtx.rayreconstruction", float, reflectionHitDistanceMaxRoughness, 0.3f, "Largest perceptual roughness that gets a mirror-direction hit distance (NvRTX uses 0.3 for its reflection motion vectors).");
    RTX_OPTION("rtx.rayreconstruction", float, reflectionHitDistanceMissValue, 65504.0f, "Hit distance written when the mirror-direction ray hits nothing. DLSS-RR guide 3.4.9: FP16_MAX (65504) for sky; 0 = unknown (what a missed specular path wrote before 0040).");
    RTX_OPTION("rtx.rayreconstruction", bool, enableDisocclusionMaskBlur, false, "Enables blurring of disocclusion mask to suppress instabilities due to abrupt mask value changes.");
    RTX_OPTION("rtx.rayreconstruction", uint, disocclusionMaskBlurRadius, 32, "Pixel radius to use for blurring disocclusion mask.");
    RTX_OPTION("rtx.rayreconstruction", float, disocclusionMaskBlurNormalizedGaussianWeightSigma, 0.5f,
               "Normalized Gaussian weight sigma to use for blurring disocclusion mask.\n"
               "The sigma is applied to the normalized blur kernel radius extents (i.e. <0, 1>).")
    RTX_OPTION("rtx.rayreconstruction", bool, enableTransformerModelD, false, "");
    // [nfs2se 0048] The headlamp footprint (research/image-stability-capi.md 28): surfaces the car lamps light (the API lights whose handle carries "LAMP" in its upper 32 bits) get DLSS-RR's
    // history pulled down, per pixel: the primary disocclusion mask is raised to this value (10000 = the gbuffer's own "discard history", the full reset), fading out at the cone's and the reach's edge.
    // A car-fixed light pool moves against the road it lights, and RR's history smears it (softer, dimmer, less grain); the higher the value, the more it reads the raw 1-3 samples (sharper, grainier).
    RTX_OPTION("rtx.rayreconstruction", float, headlampFootprintStrength, 0.0f, "Headlamp footprint: the disocclusion value (log-interpolated) given to surfaces lit by the car lamps; <= 1 = off, 10000 = full history reset. Needs enableDisocclusionMaskBlur = False.");
    RTX_OPTION("rtx.rayreconstruction", float, headlampFootprintMinIrradiance, 0.5f, "Headlamp footprint reach: a lamp's irradiance on a surface square to its beam, luminance x pi r^2 x cone shaping / d^2 (radiance units of the lamp); the footprint fades from 0 at half this to full at twice it.");
    // [nfs2se 0051] The lamp gain (research/image-stability-capi.md 33).  A car-fixed light pool slides over the road it lights, so DLSS-RR's history of a road point is always the light of an earlier frame.  The colour
    // is divided by a smooth analytic gain, 1 + (the lamps' irradiance on the road plane) / this value, before DLSS-RR and multiplied by the same gain at output resolution after it: the history then holds the road, not the
    // moving light.  No light is added or removed.  Best value = the irradiance the rest of the scene gives the road, in the units of headlampFootprintMinIrradiance with the road's own cosine.
    RTX_OPTION("rtx.rayreconstruction", float, headlampGainReference, 0.0f, "Headlamp gain around DLSS-RR: the reference irradiance (the scene's light on the road without the car lamps); 0 = off. The colour is divided by 1 + lamp irradiance / reference before DLSS-RR and multiplied back after it.");

  private:
    void initializeRayReconstruction(Rc<DxvkContext> pRenderContext);
    bool updateHeadlampGain(Rc<RtxContext> ctx); // [nfs2se 0051] fills m_headlampGainConstants; false = no gain this frame
    void dispatchHeadlampGain(Rc<RtxContext> ctx, const Rc<DxvkImageView>& color, bool multiply); // [nfs2se 0051]

    bool                        m_biasCurrentColorEnabled = true;
    RayReconstructionModel      m_prevModel;
    bool                        m_prevEnableTransformerModelD;

    Rc<DxvkBuffer> m_constants;
    Rc<DxvkBuffer> m_headlampGainConstants; // [nfs2se 0051]
    std::unique_ptr<NGXRayReconstructionContext> m_rayReconstructionContext;
  };
} // namespace dxvk
