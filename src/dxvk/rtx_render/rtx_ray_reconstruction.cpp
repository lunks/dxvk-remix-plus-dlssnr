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
#include <locale>
#include <codecvt>
#include <cassert>

#include "rtx.h"
#include "rtx_context.h"
#include "rtx_options.h"
#include "rtx/pass/tonemap/tonemapping.h"
#include "rtx/pass/ray_reconstruction/ray_reconstruction.h"
#include "dxvk_device.h"
#include "rtx_dlss.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_ngx_wrapper.h"
#include "rtx_shader_manager.h"
#include "rtx_imgui.h"
#include "rtx_debug_view.h"

#include "rtx_matrix_helpers.h"

#include "rtx_ngx_wrapper.h"

#include "rtx_shaders/prepare_ray_reconstruction.h"
#include "rtx_shaders/headlamp_gain.h" // [nfs2se 0051]
#include "rtx/pass/ray_reconstruction/headlamp_gain.h" // [nfs2se 0051]
#include "rtx_shader_manager.h"
#include "rtx_ray_reconstruction.h"
#include "rtx_restir_gi_rayquery.h"
#include "rtx_light_manager.h" // [nfs2se 0048]
#include "../util/log/log.h" // [nfs2se 0048]
#include "../util/util_string.h" // [nfs2se 0048]
#include <algorithm> // [nfs2se 0048]
#include <cmath> // [nfs2se 0048]

namespace dxvk {

  // Defined within an unnamed namespace to ensure unique definition across binary
  namespace {
    class PrepareRayReconstructionShader : public ManagedShader {
      SHADER_SOURCE(PrepareRayReconstructionShader, VK_SHADER_STAGE_COMPUTE_BIT, prepare_ray_reconstruction)

        BEGIN_PARAMETER()
        CONSTANT_BUFFER(RAY_RECONSTRUCTION_CONSTANTS_INPUT)
        // Primary surface data
        TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_INDIRECT_SPECULAR_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_ATTENUATION_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_VIRTUAL_WORLD_SHADING_NORMAL_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_CONE_RADIUS_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_DISOCCLUSION_MASK_INPUT)
        // Secondary surface data
        TEXTURE2D(RAY_RECONSTRUCTION_SECONDARY_ALBEDO_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_SECONDARY_SPECULAR_ALBEDO_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_SECONDARY_ATTENUATION_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_SECONDARY_VIRTUAL_WORLD_SHADING_NORMAL_INPUT)

        TEXTURE2D(RAY_RECONSTRUCTION_SHARED_FLAGS_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_NORMALS_DLSSRR_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_DEPTHS_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_MOTION_VECTOR_INPUT)
        TEXTURE2D(RAY_RECONSTRUCTION_WORLD_POSITION_INPUT)

        RW_TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_ALBEDO_INPUT_OUTPUT)
        RW_TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_SPECULAR_ALBEDO_INPUT_OUTPUT)
        RW_TEXTURE2D(RAY_RECONSTRUCTION_FOOTPRINT_MASK_INPUT_OUTPUT)

        RW_TEXTURE2D(RAY_RECONSTRUCTION_DEBUG_VIEW_OUTPUT)
        RW_TEXTURE2D(RAY_RECONSTRUCTION_PRIMARY_DISOCCLUSION_MASK_OUTPUT)

        END_PARAMETER()
    };

    // [nfs2se 0051]
    class HeadlampGainShader : public ManagedShader {
      SHADER_SOURCE(HeadlampGainShader, VK_SHADER_STAGE_COMPUTE_BIT, headlamp_gain)

      PUSH_CONSTANTS(HeadlampGainPush)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HEADLAMP_GAIN_CONSTANTS_INPUT)
        RW_TEXTURE2D(HEADLAMP_GAIN_COLOR_INPUT_OUTPUT)
      END_PARAMETER()
    };
  }

  DxvkRayReconstruction::DxvkRayReconstruction(DxvkDevice* device)
    : DxvkDLSS(device)
    , m_prevModel(model())
    , m_prevEnableTransformerModelD(enableTransformerModelD()) {

    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
    info.size = sizeof(RayReconstructionArgs);
    m_constants = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "DLSS-RR constant buffer");
    info.size = sizeof(HeadlampGainArgs); // [nfs2se 0051]
    m_headlampGainConstants = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Headlamp gain constant buffer");
  }

  void DxvkRayReconstruction::prewarmShaders(DxvkPipelineManager& pipelineManager) const {
    if (!RtxOptions::enableRayReconstruction()) {
      return;
    }

    PrepareRayReconstructionShader::getShader();
    HeadlampGainShader::getShader(); // [nfs2se 0051]
  }

  bool DxvkRayReconstruction::supportsRayReconstruction() const {
    return m_device->getCommon()->metaNGXContext().supportsRayReconstruction();
  }

  DxvkRayReconstruction::RayReconstructionParticleBufferMode DxvkRayReconstruction::getParticleBufferMode() {
    return RtxOptions::isRayReconstructionEnabled() ? particleBufferMode() : RayReconstructionParticleBufferMode::None;
  }

  void DxvkRayReconstruction::release() {
    m_rayReconstructionContext = {};
    mRecreate = true;
  }
  
  void DxvkRayReconstruction::onDestroy() {
    release();
  }

  bool DxvkRayReconstruction::useRayReconstruction() const {
    return supportsRayReconstruction() && RtxOptions::isRayReconstructionEnabled();
  }

  bool DxvkRayReconstruction::denoiseSecondarySignalWithExternalDenoiser() const {
    return useRayReconstruction() && !enableNRDForTraining() && preprocessSecondarySignal();
  }

  // [nfs2se 0051]
  bool DxvkRayReconstruction::updateHeadlampGain(Rc<RtxContext> ctx) {
    // shortcut: the lamp's height above the road and the beam's dip below it are the car mods' own numbers (1 unit = 1 m), measure the road from the G-buffer when a car carries its lamps elsewhere.
    // A wrong plane only leaves some lag; the gain cancels whatever it is.
    constexpr float kLampHeight = 0.57f;
    constexpr float kBeamDip = 0.01745f; // 1 degree
    constexpr float kMaxGain = 64.0f;
    constexpr float kMinLampSpacing = 0.2f;

    const float reference = headlampGainReference();
    HeadlampGainArgs args = { };

    if (reference > 0.0f) {
      SceneManager& sceneManager = device()->getCommon()->getSceneManager();
      const RtCamera& camera = sceneManager.getCamera();
      const Vector3 cameraPosition = camera.getPosition();
      const Vector3 cameraUp = camera.getUp();

      std::vector<LightManager::HeadlampInfo> lamps;
      sceneManager.getLightManager().collectHeadlamps(lamps);

      for (const LightManager::HeadlampInfo& lamp : lamps) {
        if (args.lampCount == HEADLAMP_GAIN_MAX_LAMPS) {
          break;
        }
        // The car's sideways axis: from this lamp to the farthest lamp of the same car (the handle without its lamp index)
        Vector3 across(0.0f, 0.0f, 0.0f);
        for (const LightManager::HeadlampInfo& other : lamps) {
          const Vector3 offset = other.position - lamp.position;
          if ((other.handle >> 8) == (lamp.handle >> 8) && lengthSqr(offset) > lengthSqr(across)) {
            across = offset;
          }
        }
        const Vector3 beamUp = cross(lamp.axis, across);
        if (length(across) < kMinLampSpacing || length(beamUp) < 0.5f * length(across)) {
          continue; // no road plane from this lamp alone: it stays with DLSS-RR as before
        }
        const Vector3 axis = normalize(lamp.axis);
        const Vector3 upright = normalize(beamUp) * (dot(beamUp, cameraUp) < 0.0f ? -1.0f : 1.0f);
        const Vector3 roadUp = normalize(upright - axis * kBeamDip);

        HeadlampGainLamp& out = args.lamps[args.lampCount++];
        out.positionRadius = vec4(vec3(lamp.position - cameraPosition), lamp.radius);
        out.axisCosCone = vec4(vec3(axis), lamp.cosCone);
        out.softnessFocusLuminance = vec4(lamp.softness, lamp.focus, lamp.luminance, 0.0f);
        out.roadUpHeight = vec4(vec3(roadUp), kLampHeight);
      }

      // The view ray of a screen UV (top left origin), as cameraScreenUVToDirection has it: linear in the UV before its normalisation
      for (uint32_t i = 0; i < 2; ++i) {
        const Matrix4d& projectionToView = i == 0 ? camera.getProjectionToViewJittered() : camera.getProjectionToView();
        const auto ray = [&](double ndcX, double ndcY) {
          const Vector4d view = projectionToView * Vector4d(ndcX, ndcY, 1.0, 1.0);
          const Vector4d world = camera.getViewToWorld() * Vector4d(view.x, view.y, view.z, 0.0);
          return Vector3(float(world.x), float(world.y), float(world.z));
        };
        const Vector3 origin = ray(-1.0, 1.0);
        args.rayOrigin[i] = vec4(vec3(origin), 0.0f);
        args.rayDx[i] = vec4(vec3(ray(1.0, 1.0) - origin), 0.0f);
        args.rayDy[i] = vec4(vec3(ray(-1.0, -1.0) - origin), 0.0f);
      }
      args.reference = reference;
      args.maxGain = kMaxGain;
    }

    static float sLastReference = -1.0f;
    static uint32_t sLastCount = ~0u;
    if (reference != sLastReference || args.lampCount != sLastCount) {
      sLastReference = reference;
      sLastCount = args.lampCount;
      Logger::info(str::format("[nfs2se lampgain] rtx.rayreconstruction.headlampGainReference ", reference, " (0 = off), ", args.lampCount, " lamp(s) with a road plane",
                               args.lampCount ? str::format(", max gain ", kMaxGain, ", first lamp road up ", args.lamps[0].roadUpHeight.x, " ", args.lamps[0].roadUpHeight.y, " ", args.lamps[0].roadUpHeight.z,
                                                            " height ", kLampHeight, " luminance ", args.lamps[0].softnessFocusLuminance.z) : std::string()));
    }

    if (args.lampCount == 0) {
      return false;
    }
    ctx->updateBuffer(m_headlampGainConstants, 0, sizeof(args), &args);
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_headlampGainConstants);
    return true;
  }

  // [nfs2se 0051]
  void DxvkRayReconstruction::dispatchHeadlampGain(Rc<RtxContext> ctx, const Rc<DxvkImageView>& color, bool multiply) {
    ScopedGpuProfileZone(ctx, "Headlamp Gain");
    const VkExtent3D extent = color->imageInfo().extent;

    HeadlampGainPush push = { };
    push.imageSize = { extent.width, extent.height };
    push.multiply = multiply ? 1 : 0;

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HeadlampGainShader::getShader());
    ctx->pushConstants(0, sizeof(push), &push);
    ctx->bindResourceBuffer(HEADLAMP_GAIN_CONSTANTS_INPUT, DxvkBufferSlice(m_headlampGainConstants, 0, m_headlampGainConstants->info().size));
    ctx->bindResourceView(HEADLAMP_GAIN_COLOR_INPUT_OUTPUT, color, nullptr);

    const VkExtent3D workgroups = util::computeBlockCount(extent, VkExtent3D { HEADLAMP_GAIN_TILE_SIZE, HEADLAMP_GAIN_TILE_SIZE, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  void DxvkRayReconstruction::dispatch(
      Rc<RtxContext> ctx,
      DxvkBarrierSet& barriers,
      const Resources::RaytracingOutput& rtOutput,
      bool resetHistory,
      float frameTimeMilliseconds) {
    ScopedGpuProfileZone(ctx, "Ray Reconstruction");
    ctx->setFramePassStage(RtxFramePassStage::DLSSRR);

    if (!useRayReconstruction()) {
      return;
    }

    bool dlssAutoExposure = true;
    mRecreate |= (mAutoExposure != dlssAutoExposure)
      || m_prevModel != model()
      || m_prevEnableTransformerModelD != enableTransformerModelD();
    mAutoExposure = dlssAutoExposure;
    m_prevModel = model();
    m_prevEnableTransformerModelD = enableTransformerModelD();

    if (mRecreate) {
      initializeRayReconstruction(ctx);
      mRecreate = false;
    }

    SceneManager& sceneManager = device()->getCommon()->getSceneManager();
    DebugView& debugView = ctx->getDevice()->getCommon()->metaDebugView();

    // prepare DLSS-RR inputs
    VkExtent3D workgroups = util::computeBlockCount(rtOutput.m_compositeOutputExtent, VkExtent3D { 16, 16, 1 });

    // Use DLSS-RR surface replacement. Translucent surfaces with significant refraction are excluded 
    // from surface replacement and its surface motion vector will be used.
    auto motionVectorInput = &rtOutput.m_primaryScreenSpaceMotionVectorDLSSRR;
    auto depthInput = &rtOutput.m_primaryDepthDLSSRR.resource(Resources::AccessType::Read);
    
    {
      ScopedGpuProfileZone(ctx, "Prepare DLSS");

      RayReconstructionArgs constants = { };
      constants.camera = sceneManager.getCamera().getShaderConstants();
      constants.combineSpecularAlbedo = combineSpecularAlbedo() ? 1 : 0;
      constants.debugView = rtOutput.m_raytraceArgs.debugView;
      constants.debugKnob = rtOutput.m_raytraceArgs.debugKnob;
      constants.enableDemodulateRoughness = demodulateRoughness() ? 1 : 0;
      constants.upscalerRoughnessDemodulationMultiplier = upscalerRoughnessDemodulationMultiplier();
      constants.upscalerRoughnessDemodulationOffset = upscalerRoughnessDemodulationOffset();
      constants.particleBufferMode = (uint32_t)getParticleBufferMode();
      constants.frameIdx = rtOutput.m_raytraceArgs.frameIdx;
      constants.enableDisocclusionMaskBlur = enableDisocclusionMaskBlur();
      constants.disocclusionMaskBlurRadius = disocclusionMaskBlurRadius();
      constants.rcpSquaredDisocclusionMaskBlurGaussianWeightSigma = 1.0f / (disocclusionMaskBlurNormalizedGaussianWeightSigma() * disocclusionMaskBlurNormalizedGaussianWeightSigma());
      constants.enableReSTIRGI = RtxOptions::useReSTIRGI();

      // [nfs2se 0048] the headlamp footprint: the lit car lamps' cones for the prepare pass, which raises the primary disocclusion mask where they light the surface
      if (headlampFootprintStrength() > 1.0f) {
        if (enableDisocclusionMaskBlur()) {
          static bool sBlurSaid = false;
          if (!sBlurSaid) {
            sBlurSaid = true;
            Logger::warn("[nfs2se rrfoot] headlampFootprintStrength is set but enableDisocclusionMaskBlur is True: the footprint needs the blur off and is NOT applied");
          }
        } else {
          std::vector<LightManager::HeadlampInfo> lamps;
          sceneManager.getLightManager().collectHeadlamps(lamps);
          const uint32_t count = uint32_t(std::min<size_t>(lamps.size(), RAY_RECONSTRUCTION_MAX_HEADLAMPS));
          constants.headlampCount = count;
          constants.headlampLogStrength = std::log(std::min(headlampFootprintStrength(), 60000.0f));
          constants.headlampMinIrradiance = std::max(headlampFootprintMinIrradiance(), 1e-6f);
          for (uint32_t i = 0; i < count; ++i) {
            const LightManager::HeadlampInfo& lamp = lamps[i];
            constants.headlampPositionRadius[i] = vec4(lamp.position.x, lamp.position.y, lamp.position.z, lamp.radius);
            constants.headlampAxisCosCone[i] = vec4(lamp.axis.x, lamp.axis.y, lamp.axis.z, lamp.cosCone);
            constants.headlampSoftnessFocusLuminance[i] = vec4(lamp.softness, lamp.focus, lamp.luminance, 0.0f);
          }
          static uint32_t sLastCount = ~0u;
          if (count != sLastCount) {
            sLastCount = count;
            Logger::info(str::format("[nfs2se rrfoot] headlamp footprint: ", count, " lamp(s), strength ", headlampFootprintStrength(), ", min irradiance ", headlampFootprintMinIrradiance(),
                                     count ? str::format(", first lamp radius ", lamps[0].radius, " cos(cone) ", lamps[0].cosCone, " softness ", lamps[0].softness, " luminance ", lamps[0].luminance) : std::string()));
          }
        }
      }

      ctx->updateBuffer(m_constants, 0, sizeof(constants), &constants);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_constants);

      // Inputs

      ctx->bindResourceBuffer(RAY_RECONSTRUCTION_CONSTANTS_INPUT, DxvkBufferSlice(m_constants, 0, m_constants->info().size));

      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_INDIRECT_SPECULAR_INPUT, rtOutput.m_primaryIndirectSpecularRadiance.view(Resources::AccessType::Read), nullptr);
      // Primary data
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_ATTENUATION_INPUT, rtOutput.m_primaryAttenuation.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_VIRTUAL_WORLD_SHADING_NORMAL_INPUT, rtOutput.m_primaryVirtualWorldShadingNormalPerceptualRoughness.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_DISOCCLUSION_MASK_INPUT, rtOutput.m_primaryDisocclusionThresholdMix.view, nullptr);

      // Secondary data
      ctx->bindResourceView(RAY_RECONSTRUCTION_SECONDARY_ALBEDO_INPUT, rtOutput.m_secondaryAlbedo.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_SECONDARY_SPECULAR_ALBEDO_INPUT, rtOutput.m_secondarySpecularAlbedo.view(Resources::AccessType::Read), nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_SECONDARY_ATTENUATION_INPUT, rtOutput.m_secondaryAttenuation.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_SECONDARY_VIRTUAL_WORLD_SHADING_NORMAL_INPUT, rtOutput.m_secondaryVirtualWorldShadingNormalPerceptualRoughness.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_CONE_RADIUS_INPUT, rtOutput.m_primaryConeRadius.view, nullptr);

      ctx->bindResourceView(RAY_RECONSTRUCTION_SHARED_FLAGS_INPUT, rtOutput.m_sharedFlags.view, nullptr);
      // DLSSRR data
      ctx->bindResourceView(RAY_RECONSTRUCTION_NORMALS_DLSSRR_INPUT, rtOutput.m_primaryWorldShadingNormalDLSSRR.view(Resources::AccessType::Read), nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_DEPTHS_INPUT, depthInput->view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_MOTION_VECTOR_INPUT, motionVectorInput->view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_WORLD_POSITION_INPUT, rtOutput.getCurrentPrimaryWorldPositionWorldTriangleNormal().view(Resources::AccessType::Read), nullptr); // [nfs2se 0048]

      // Inputs/Outputs

      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_ALBEDO_INPUT_OUTPUT, rtOutput.m_primaryAlbedo.view, nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_SPECULAR_ALBEDO_INPUT_OUTPUT,
        rtOutput.m_primarySpecularAlbedo.view(Resources::AccessType::ReadWrite), nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_FOOTPRINT_MASK_INPUT_OUTPUT, rtOutput.m_primaryDisocclusionThresholdMix.view, nullptr); // [nfs2se 0048]

      // Outputs

      ctx->bindResourceView(RAY_RECONSTRUCTION_DEBUG_VIEW_OUTPUT, debugView.getDebugOutput(), nullptr);
      ctx->bindResourceView(RAY_RECONSTRUCTION_PRIMARY_DISOCCLUSION_MASK_OUTPUT, rtOutput.m_primaryDisocclusionMaskForRR.view(Resources::AccessType::Write), nullptr);

      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PrepareRayReconstructionShader::getShader());

      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
    }

    // [nfs2se 0051] take the lamps' gain out of everything DLSS-RR blends: the colour and the layer it adds on top
    const bool headlampGain = updateHeadlampGain(ctx);
    if (headlampGain) {
      dispatchHeadlampGain(ctx, rtOutput.m_compositeOutput.view(Resources::AccessType::ReadWrite), false);
      if (getParticleBufferMode() == RayReconstructionParticleBufferMode::RayReconstructionUpscaling) {
        dispatchHeadlampGain(ctx, rtOutput.m_rayReconstructionParticleBuffer.view, false);
      }
    }

    {
      // The DLSS y coordinate is pointing down
      float jitterOffset[2];
      RtCamera& camera = sceneManager.getCamera();
      camera.getJittering(jitterOffset);
      mMotionVectorScale = MotionVectorScale::Absolute;

      float motionVectorScale[2] = { 1.f, 1.f };

      std::vector<Rc<DxvkImageView>> pInputs = {
        rtOutput.m_compositeOutput.view(Resources::AccessType::Read),
        motionVectorInput->view,
        depthInput->view,
        rtOutput.m_primaryVirtualWorldShadingNormalPerceptualRoughness.view,
        rtOutput.getCurrentPrimaryWorldPositionWorldTriangleNormal().view(Resources::AccessType::Read),
        rtOutput.m_primaryAlbedo.view,
        rtOutput.m_sharedBiasCurrentColorMask.view(Resources::AccessType::Read),
        rtOutput.m_rayReconstructionParticleBuffer.view,
        rtOutput.m_primaryWorldShadingNormalDLSSRR.view(Resources::AccessType::Read),
        rtOutput.m_primarySpecularAlbedo.view(Resources::AccessType::Read),
        rtOutput.m_primaryPerceptualRoughness.view,
        rtOutput.m_rayReconstructionHitDistance.view(Resources::AccessType::Read)
      };
      pInputs.push_back(rtOutput.m_primaryAnimatedTextureMask.view); // [nfs2se 0039]
      pInputs.push_back(rtOutput.m_primaryDisocclusionThresholdMix.view); // [nfs2se 0048] written by the prepare pass above (the headlamp footprint)

      const DxvkAutoExposure& autoExposure = device()->getCommon()->metaAutoExposure();
      if (!mAutoExposure) {
        pInputs.push_back(autoExposure.getExposureTexture().view);
      }

      std::vector<Rc<DxvkImageView>> pOutputs = {
        rtOutput.m_sharedBiasCurrentColorMask.view(Resources::AccessType::Write),
        rtOutput.m_finalOutput.view(Resources::AccessType::Write)
      };

      for (auto input : pInputs) {
        if (input == nullptr) {
          continue;
        }
        
        barriers.accessImage(
          input->image(),
          input->imageSubresources(),
          input->imageInfo().layout,
          input->imageInfo().stages,
          input->imageInfo().access,
          input->imageInfo().layout,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT);

#ifdef REMIX_DEVELOPMENT
        ctx->cacheResourceAliasingImageView(input);
#endif
      }

      for (auto output : pOutputs) {
        barriers.accessImage(
          output->image(),
          output->imageSubresources(),
          output->imageInfo().layout,
          output->imageInfo().stages,
          output->imageInfo().access,
          output->imageInfo().layout,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT);

#ifdef REMIX_DEVELOPMENT
        ctx->cacheResourceAliasingImageView(output);
#endif
      }

      barriers.recordCommands(ctx->getCommandList());


      // Note: DLSS-RR currently uses DLSS's depth input for "linear view depth", which is what our virtual linear view Z represents (not quite depth in the
      // technical sense but this is likely what they mean).
      auto normalsInput = &rtOutput.m_primaryWorldShadingNormalDLSSRR.resource(Resources::AccessType::Read);
      // Note: Texture contains specular albedo in this case as DLSS happens after demodulation
      auto specularAlbedoInput = &rtOutput.m_primarySpecularAlbedo.resource(Resources::AccessType::Read);
      m_rayReconstructionContext->setWorldToViewMatrix(camera.getWorldToView());
      m_rayReconstructionContext->setViewToProjectionMatrix(camera.getViewToProjection());

      // Note: Add texture inputs added here to the pInputs array above to properly access the images.
      NGXRayReconstructionContext::NGXBuffers buffers;
      buffers.pUnresolvedColor = &rtOutput.m_compositeOutput.resource(Resources::AccessType::Read);
      buffers.pResolvedColor = &rtOutput.m_finalOutput.resource(Resources::AccessType::Write);
      buffers.pMotionVectors = motionVectorInput;
      buffers.pDepth = depthInput;
      buffers.pDiffuseAlbedo = &rtOutput.m_primaryAlbedo;
      buffers.pSpecularAlbedo = specularAlbedoInput;
      buffers.pExposure = &autoExposure.getExposureTexture();
      buffers.pPosition = &rtOutput.getCurrentPrimaryWorldPositionWorldTriangleNormal().resource(Resources::AccessType::Read);
      buffers.pNormals = normalsInput;
      buffers.pRoughness = &rtOutput.m_primaryPerceptualRoughness;
      buffers.pBiasCurrentColorMask = &rtOutput.m_sharedBiasCurrentColorMask.resource(Resources::AccessType::Read);
      buffers.pHitDistance = useSpecularHitDistance() ? &rtOutput.m_rayReconstructionHitDistance.resource(Resources::AccessType::Read) : nullptr;
      buffers.pInTransparencyLayer = getParticleBufferMode() == RayReconstructionParticleBufferMode::RayReconstructionUpscaling ? &rtOutput.m_rayReconstructionParticleBuffer : nullptr;
      buffers.pDisocclusionMask = enableDisocclusionMaskBlur()
        ? &rtOutput.m_primaryDisocclusionMaskForRR.resource(Resources::AccessType::Read)
        : &rtOutput.m_primaryDisocclusionThresholdMix;

      buffers.pAnimatedTextureMask = enableAnimatedTextureMask() ? &rtOutput.m_primaryAnimatedTextureMask : nullptr; // [nfs2se 0039]

      NGXRayReconstructionContext::NGXSettings settings;
      settings.resetAccumulation = resetHistory;
      settings.antiGhost = m_biasCurrentColorEnabled;
      settings.preExposure = mPreExposure;
      settings.jitterOffset[0] = jitterOffset[0];
      settings.jitterOffset[1] = jitterOffset[1];
      settings.motionVectorScale[0] = motionVectorScale[0];
      settings.motionVectorScale[1] = motionVectorScale[1];
      settings.autoExposure = mAutoExposure;
      settings.frameTimeMilliseconds = frameTimeMilliseconds;

      m_rayReconstructionContext->evaluateRayReconstruction(ctx, buffers, settings);

      for (auto output : pOutputs) {
        barriers.accessImage(
          output->image(),
          output->imageSubresources(),
          output->imageInfo().layout,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT,
          output->imageInfo().layout,
          output->imageInfo().stages,
          output->imageInfo().access);

        ctx->getCommandList()->trackResource<DxvkAccess::None>(output);
        ctx->getCommandList()->trackResource<DxvkAccess::Write>(output->image());
      }
      barriers.recordCommands(ctx->getCommandList());
    }

    // [nfs2se 0051] and put it back, at output resolution
    if (headlampGain) {
      dispatchHeadlampGain(ctx, rtOutput.m_finalOutput.view(Resources::AccessType::ReadWrite), true);
    }
  }

  void DxvkRayReconstruction::showRayReconstructionImguiSettings(bool showAdvancedSettings) {
    RemixGui::Checkbox("Anti-Ghost", &m_biasCurrentColorEnabled);

    if (showAdvancedSettings) {
      bool presetChanged = RemixGui::Combo("DLSS-RR Preset", &pathTracerPresetObject(), "Default\0ReSTIR Finetuned\0");
      if (presetChanged) {
        RtxOptions::updatePathTracerPreset(pathTracerPreset());
      }

      constexpr ImGuiSliderFlags sliderFlags = ImGuiSliderFlags_AlwaysClamp;

      RemixGui::Combo("Particle Mode", &particleBufferModeObject(), "None\0DLSS-RR Upscaling\0");
      RemixGui::Checkbox("Use Specular Hit Distance", &useSpecularHitDistanceObject());
      RemixGui::Checkbox("Preserve Settings in Native Mode", &preserveSettingsInNativeModeObject());
      RemixGui::Checkbox("Combine Specular Albedo", &combineSpecularAlbedoObject());
      RemixGui::Checkbox("DLSS-RR Demodulate Attenuation", &demodulateAttenuationObject());
      RemixGui::Checkbox("DLSS-RR Detail Enhancement", &enableDetailEnhancementObject());
      RemixGui::Checkbox("Preprocess Secondary Signal", &preprocessSecondarySignalObject());
      RemixGui::Checkbox("DLSS-RR Demodulate Roughness", &demodulateRoughnessObject());
      RemixGui::DragFloat("DLSS-RR Roughness Sensitivity", &upscalerRoughnessDemodulationOffsetObject(), 0.01f, 0.0f, 2.0f, "%.3f");
      RemixGui::DragFloat("DLSS-RR Roughness Multiplier", &upscalerRoughnessDemodulationMultiplierObject(), 0.01f, 0.0f, 20.0f, "%.3f");
      RemixGui::Checkbox("Composite Volumetric Light", &compositeVolumetricLightObject());
      RemixGui::Checkbox("Transformer Model D", &enableTransformerModelDObject());

      if (RemixGui::CollapsingHeader("Disocclusion Mask")) {
        ImGui::Indent();

        RemixGui::Checkbox("Blur", &enableDisocclusionMaskBlurObject());
        RemixGui::DragInt("Blur Radius", &disocclusionMaskBlurRadiusObject(), 1.f, 1, 64, "%d", sliderFlags);
        RemixGui::DragFloat("Blur Normalized Gaussian Weight Sigma", &disocclusionMaskBlurNormalizedGaussianWeightSigmaObject(), 0.01f, 0.0f, 3.0f, "%.3f", sliderFlags);

        ImGui::Unindent();
      }
    }
  }

  void DxvkRayReconstruction::setSettings(const uint32_t displaySize[2], const DLSSProfile profile, uint32_t outRenderSize[2]) {
    ScopedCpuProfileZone();
    // Handle the "auto" case, this is the param we'll pass to determine optimal resolution setting
    DLSSProfile actualProfile = profile;
    if (actualProfile == DLSSProfile::Auto) {
      actualProfile = getAutoProfile(displaySize[0], displaySize[1]);
    }

    if (mActualProfile == actualProfile && displaySize[0] == mDLSSOutputSize[0] && displaySize[1] == mDLSSOutputSize[1]) {
      // Nothing changed that would alter DLSS resolution(s), so return the last cached optimal render size
      outRenderSize[0] = mInputSize[0];
      outRenderSize[1] = mInputSize[1];
      return;
    }

    mActualProfile = actualProfile;

    // We need to force a recreation of resources before running DLSS.
    mRecreate = true;

    // Update our requested profile
    mProfile = profile;

    NVSDK_NGX_PerfQuality_Value perfQuality = profileToQuality(mActualProfile);

    if (!m_rayReconstructionContext) {
      m_rayReconstructionContext = m_device->getCommon()->metaNGXContext().createRayReconstructionContext();
    }
    if (m_rayReconstructionContext) {
      const auto optimalSettings = m_rayReconstructionContext->queryOptimalSettings(displaySize, perfQuality);

      mInputSize[0] = outRenderSize[0] = optimalSettings.optimalRenderSize[0];
      mInputSize[1] = outRenderSize[1] = optimalSettings.optimalRenderSize[1];
    }

    mDLSSOutputSize[0] = displaySize[0];
    mDLSSOutputSize[1] = displaySize[1];

    // Note: Input size used for DLSS must be less than or equal to the desired output size. This is a requirement of the DLSS API currently.
    assert(mInputSize[0] <= mDLSSOutputSize[0] && mInputSize[1] <= mDLSSOutputSize[1]);
  }

  void DxvkRayReconstruction::initializeRayReconstruction(Rc<DxvkContext> renderContext) {
    if (!m_rayReconstructionContext) {
      m_rayReconstructionContext = m_device->getCommon()->metaNGXContext().createRayReconstructionContext();
    }

    NVSDK_NGX_PerfQuality_Value perfQuality = profileToQuality(mActualProfile);

    if (m_rayReconstructionContext) {

      // Model to use for DLSS-RR
      NVSDK_NGX_RayReconstruction_Hint_Render_Preset dlssdModel = (model() == RayReconstructionModel::CNN)
        ? /* CNN */ NVSDK_NGX_RayReconstruction_Hint_Render_Preset_A
        : enableTransformerModelD()
          ? /* Transformer D */ NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D
          : /* Transformer E - Truthful Shrimp */ NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E;

      auto optimalSettings = m_rayReconstructionContext->queryOptimalSettings(mInputSize, perfQuality);

      m_rayReconstructionContext->initialize(renderContext, mInputSize, mDLSSOutputSize, mIsHDR, mInverseDepth, mAutoExposure, false, dlssdModel, perfQuality);
    }
  }
} // namespace dxvk