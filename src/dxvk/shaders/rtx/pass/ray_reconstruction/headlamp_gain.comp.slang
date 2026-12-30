/*
* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/ray_reconstruction/headlamp_gain.h"

layout(binding = HEADLAMP_GAIN_CONSTANTS_INPUT)
ConstantBuffer<HeadlampGainArgs> cb;

layout(rgba16f, binding = HEADLAMP_GAIN_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> Color;

layout(push_constant)
ConstantBuffer<HeadlampGainPush> push;

// Irradiance of one lamp where the view ray meets the road plane under its car.  A function of the screen position alone (no G-buffer): it has no edge at a silhouette and is exact at both resolutions.
float roadIrradiance(HeadlampGainLamp lamp, float3 ray)
{
  const float3 up = lamp.roadUpHeight.xyz;
  const float height = lamp.roadUpHeight.w;
  const float cameraToPlane = dot(lamp.positionRadius.xyz, up) - height;
  const float slope = dot(ray, up);
  if (cameraToPlane >= 0.0 || slope >= -1e-6)
  {
    return 0.0; // the camera is below the road, or the ray never meets it
  }

  const float3 toRoad = ray * (cameraToPlane / slope) - lamp.positionRadius.xyz;
  const float distanceSquared = dot(toRoad, toRoad);
  const float inverseDistance = rsqrt(distanceSquared);
  const float cosTheta = dot(lamp.axisCosCone.xyz, toRoad) * inverseDistance;
  const float cosCone = lamp.axisCosCone.w;
  if (cosTheta <= cosCone)
  {
    return 0.0;
  }

  // Remix's lightShapingCalcRadialFalloff, as in 0048
  const float softened = saturate((cosTheta - cosCone) / max(lamp.softnessFocusLuminance.x, 1e-4));
  const float edge = softened * softened * (3.0 - 2.0 * softened);
  const float focus = lamp.softnessFocusLuminance.y;
  const float shaping = focus <= 0.0 ? edge : lerp(edge, 1.0, pow(cosTheta, focus) * edge);

  const float radius = lamp.positionRadius.w;
  const float cosRoad = height * inverseDistance;
  return lamp.softnessFocusLuminance.z * 3.14159265 * radius * radius * shaping * cosRoad / max(distanceSquared, radius * radius);
}

[shader("compute")]
[numthreads(HEADLAMP_GAIN_TILE_SIZE, HEADLAMP_GAIN_TILE_SIZE, 1)]
void main(uint2 pixel : SV_DispatchThreadID)
{
  if (any(pixel >= push.imageSize))
  {
    return;
  }

  const float2 uv = (float2(pixel) + 0.5) / float2(push.imageSize);
  const float3 ray = cb.rayOrigin[push.multiply].xyz + uv.x * cb.rayDx[push.multiply].xyz + uv.y * cb.rayDy[push.multiply].xyz;

  float irradiance = 0.0;
  for (uint i = 0; i < cb.lampCount; ++i)
  {
    irradiance += roadIrradiance(cb.lamps[i], ray);
  }
  if (!(irradiance > 0.0))
  {
    return;
  }

  // 1 + E / reference, rolled off smoothly towards maxGain right in front of the bumper
  const float excess = irradiance / cb.reference;
  const float gain = 1.0 + excess / (1.0 + excess / (cb.maxGain - 1.0));

  const float4 color = Color[pixel];
  Color[pixel] = float4(color.rgb * (push.multiply != 0 ? gain : 1.0 / gain), color.a);
}
