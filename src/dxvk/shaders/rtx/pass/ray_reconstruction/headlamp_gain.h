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
#pragma once

#include "rtx/utility/shader_types.h"

// [nfs2se 0051] The car lamps' light as a smooth screen-space gain taken out of DLSS-RR's input and put back on its output (research/image-stability-capi.md 33).
#define HEADLAMP_GAIN_CONSTANTS_INPUT     0
#define HEADLAMP_GAIN_COLOR_INPUT_OUTPUT  1

#define HEADLAMP_GAIN_MAX_LAMPS           8
#define HEADLAMP_GAIN_TILE_SIZE           8

// All positions are relative to the camera, world axes and units.
struct HeadlampGainLamp {
  vec4 positionRadius;
  vec4 axisCosCone;
  vec4 softnessFocusLuminance;
  vec4 roadUpHeight;             // the normal of the road under this lamp's car, the lamp's height above it
};

// Index 0: the jittered camera (render resolution); 1: the unjittered one (output resolution).  The view ray of a screen UV is rayOrigin + uv.x * rayDx + uv.y * rayDy (not normalised).
struct HeadlampGainArgs {
  vec4 rayOrigin[2];
  vec4 rayDx[2];
  vec4 rayDy[2];
  HeadlampGainLamp lamps[HEADLAMP_GAIN_MAX_LAMPS];
  uint lampCount;
  float reference;               // irradiance of the rest of the scene's light on the road
  float maxGain;
  uint pad0;
};

struct HeadlampGainPush {
  uint2 imageSize;
  uint multiply;                 // 0: divide (before DLSS-RR), 1: multiply (after it)
};
