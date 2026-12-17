// Regression for shader-slang/slang#13376: an array whose element matrices differ only in
// `row_major`/`column_major` layout is coercible to a plain array of the same matrices, like the
// matrices themselves.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type
//TEST:SIMPLE(filecheck=SPV): -target spirv-asm -profile vs_6_0 -entry vertexMain -matrix-layout-column-major
//TEST:SIMPLE(filecheck=HLSL): -target hlsl -profile vs_6_0 -entry vertexMain
//TEST:SIMPLE(filecheck=GLSL): -target glsl -profile vs_6_0 -entry vertexMain
//TEST:SIMPLE(filecheck=MSL): -target metal -entry vertexMain

cbuffer Skin
{
    row_major float4x4 bones[2];
}

struct Skinned
{
    row_major float2x3 limbMatrices[2];
}

StructuredBuffer<Skinned> skinned;

//TEST_INPUT: set outputBuffer = out ubuffer(data=[0 0 0 0 0 0 0 0], stride=4)
RWStructuredBuffer<float> outputBuffer;

// Plain (default-layout) array parameters.
float sumPlain(float4x4 b[2])
{
    return b[0][0][0] + b[1][0][0];
}

float sumFlat(float2x3 b[2])
{
    return b[0][0][0] + b[1][0][0];
}

int sumInt(int4x4 b[2])
{
    return b[0][0][0] + b[1][0][0];
}

float sumNested(float2x3 b[2][2])
{
    return b[0][0][0][0] + b[1][1][0][0];
}

// Modern-syntax (`func` + `param:` type) parameters whose element type carries an explicit
// layout: the same coercion in the opposite direction.
func sumRowMajor(m: row_major float4x4[2]) -> float
{
    return m[0][0][0] + m[1][0][0];
}

func sumColumnMajor(m: column_major float2x3[2]) -> float
{
    return m[0][0][0] + m[1][0][0];
}

func sumIntRowMajor(m: row_major int4x4[2]) -> int
{
    return m[0][0][0] + m[1][0][0];
}

func sumNestedRowMajor(m: row_major float2x3[2][2]) -> float
{
    return m[0][0][0][0] + m[1][1][0][0];
}

[numthreads(1, 1, 1)]
void computeMain()
{
    float4x4 plain[2];
    plain[0] = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    plain[1] = float4x4(2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2);

    // Plain array passed to a row_major parameter.
    outputBuffer[0] = sumRowMajor(plain);

    // Row_major local assigned from a plain array, then passed to a plain parameter.
    row_major float2x3 row[2];
    row[0] = float2x3(1, 0, 0, 0, 1, 0);
    row[1] = float2x3(2, 0, 0, 0, 2, 0);
    float2x3 plainFlat[2] = row;
    outputBuffer[1] = sumFlat(plainFlat);

    // Column_major parameter, and the reverse assignment direction.
    outputBuffer[2] = sumColumnMajor(plainFlat);

    // Integer-element matrices go through the IntCast path rather than FloatCast.
    int4x4 plainInt[2];
    plainInt[0] = int4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    plainInt[1] = int4x4(4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4);
    outputBuffer[3] = float(sumIntRowMajor(plainInt));

    // Nested arrays exercise the recursive form of the coercion.
    float2x3 nested[2][2];
    nested[0][0] = float2x3(1, 0, 0, 0, 1, 0);
    nested[0][1] = float2x3(0, 0, 0, 0, 0, 0);
    nested[1][0] = float2x3(0, 0, 0, 0, 0, 0);
    nested[1][1] = float2x3(6, 0, 0, 0, 6, 0);
    outputBuffer[4] = sumNestedRowMajor(nested);
    row_major float2x3 nestedRow[2][2] = nested;
    outputBuffer[5] = sumNested(nestedRow);

    // A layout-qualified cbuffer array passed to a plain array parameter (the reported repro),
    // and assigned to a local plain array. The uniform data is all zeros here, so the sums are
    // zero; these lines still prove the coercions compile and run.
    outputBuffer[6] = sumPlain(bones);
    float4x4 localBones[2] = bones;
    outputBuffer[7] = sumPlain(localBones);
}

[shader("vertex")]
float4 vertexMain(float3 positionInMesh : POSITION, uint i : BLENDINDICES) : SV_Position
{
    // The reported repro: a `row_major` cbuffer array passed to a plain array parameter.
    float total = sumPlain(bones);

    // Assigned to a local plain array and to a plain struct field.
    float4x4 localBones[2] = bones;
    total += sumPlain(localBones);

    // A struct field read out of a StructuredBuffer and passed to a plain array parameter.
    Skinned s = skinned[0];
    float2x3 limbPlain[2] = s.limbMatrices;
    total += sumFlat(limbPlain);

    return float4(positionInMesh + float3(total, total, total) * 0.0, 1);
}

// The sums above are all deterministic: 1 + 2 = 3 for the float cases, 1 + 4 = 5 for the
// integer case, 1 + 6 = 7 for the nested cases, and 0 for the cbuffer and StructuredBuffer
// passes (their backing data is all zeros), so the conversion preserves values.
// CHECK: 3.0
// CHECK: 3.0
// CHECK: 3.0
// CHECK: 5.0
// CHECK: 7.0
// CHECK: 7.0
// CHECK: 0.0
// CHECK: 0.0

// Keep the #12992 behavior this regression test guards: the explicit layout still reaches the
// SPIR-V decorations even though the array is now also coercible.
// SPV: OpMemberDecorate {{.*}} ColMajor
// SPV: OpMemberDecorate {{.*}} MatrixStride 16
// The source-target file checks below confirm the coercion lowers to per-element reads from the
// cbuffer array on every backend, not just for SPIR-V.
// HLSL: float4x4(float4x4(Skin_{{[0-9]+}}.bones_0
// GLSL: mat4x4[](mat4x4(mat4x4(Skin_{{[0-9]+}}.bones_0
// MSL: ->bones_0[int(0)])
