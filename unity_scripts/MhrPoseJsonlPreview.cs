using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

public class MhrPoseJsonlPreview : MonoBehaviour
{
    [Serializable]
    public class PoseFrame
    {
        public int frame;
        public int image_width;
        public int image_height;
        public float focal_length;
        public float principal_x;
        public float principal_y;
        public PosePerson[] people;
    }

    [Serializable]
    public class PosePerson
    {
        public float[] bbox;
        public float[] pred_cam_t;
        public string[] joint_names;
        public Vector3[] joint_positions;
        public PosePart[] parts;
        public PoseDebugAngles debug_angles;
        public PoseDebugBend debug_bend;
    }

    [Serializable]
    public class PoseDebugAngles
    {
        public float left_elbow_deg;
        public float right_elbow_deg;
        public float left_knee_deg;
        public float right_knee_deg;
    }

    [Serializable]
    public class PoseDebugBend
    {
        public Vector3 left_elbow_normal;
        public Vector3 right_elbow_normal;
        public Vector3 left_knee_normal;
        public Vector3 right_knee_normal;
    }

    [Serializable]
    public class PosePart
    {
        public string name;
        public Vector3 center;
        public Vector3 axis_x;
        public Vector3 axis_y;
        public Vector3 axis_z;
        public Vector3 size;
        public int vertex_count;
    }

    [Serializable]
    public class BoneAlignmentDebug
    {
        public string bone;
        public string endBone;
        public string targetSource;
        public bool bendNormalFlipped;
        public bool usesMhrBendNormalForTwist;
        public bool usesMhrFrontForTwist;
        public float directionErrorDeg;
        public float bendNormalErrorDeg;
        public float frontErrorDeg;
        public Vector3 mhrTargetDirection;
        public Vector3 unityFinalDirection;
        public Vector3 mhrFrontDirection;
        public Vector3 unityFrontDirection;
        public Vector3 mhrBendNormal;
        public Vector3 unityBendNormal;
        public Vector3 localEulerAngles;
        public Vector3 worldEulerAngles;
        public Vector3 axisSignUsed;
        public Vector3 remapEulerOffset;
        public Vector3 correctionEuler;
        public float twistAxisErrorDeg;
        public Vector3 twistLocalAxis;
    }

    [Serializable]
    private class BoneAim
    {
        public string bone;
        public string endBone;
        public string fromJoint;
        public string toJoint;
        [NonSerialized] public Transform boneTransform;
        [NonSerialized] public Transform endTransform;
        [NonSerialized] public Quaternion restWorldRotation;
        [NonSerialized] public Vector3 restDirectionWorld;
        [NonSerialized] public Quaternion restBasisWorldRotation;
    }

    public Transform characterRoot;
    public string poseJsonlPath = @"D:\03_Unity\UnityProjects\03_Pleiades_based_Assets\pose_preview.jsonl";
    public int personIndex = 0;
    public int frameIndex = 0;
    public bool applyOnStart = true;
    public bool applyEveryUpdate = false;
    public bool playFrames = false;
    public float playbackFps = 30.0f;
    public bool loopPlayback = true;
    public float modelScale = 1.0f;
    public Animator characterAnimator;
    public bool rebindAnimatorBeforeInitialRestCapture = true;

    [Header("MHR debug metrics")]
    public bool logDebugMetricsOnApply = true;
    public float leftElbowDeg;
    public float rightElbowDeg;
    public float leftKneeDeg;
    public float rightKneeDeg;
    public Vector3 leftElbowBendNormal;
    public Vector3 rightElbowBendNormal;
    public Vector3 leftKneeBendNormal;
    public Vector3 rightKneeBendNormal;
    public bool logBoneAlignmentOnApply = true;
    public BoneAlignmentDebug[] boneAlignmentDebug = Array.Empty<BoneAlignmentDebug>();
    public bool writeBoneAlignmentCsv = false;
    public bool appendBoneAlignmentCsv = false;
    public string boneAlignmentCsvPath = @"D:\03_Unity\UnityProjects\03_Pleiades_based_Assets\mhr_bone_alignment_log.csv";
    private bool boneAlignmentCsvHeaderWritten = false;

    [Header("Render test")]
    public Camera renderCamera;
    public string outputPngPath = @"D:\03_Unity\UnityProjects\03_Pleiades_based_Assets\pose_preview_unity.png";
    public string outputPngSequenceDir = @"D:\03_Unity\UnityProjects\03_Pleiades_based_Assets\unity_pose_frames";
    public string outputPngSequencePrefix = "unity_pose_";
    public bool transparentBackground = true;
    public bool orbitRenderCameraAroundModel = false;
    public float renderCameraOrbitYawDegrees = 180.0f;
    public Vector3 renderCameraLookAtOffset = Vector3.zero;

    [Header("MHR to Unity axis remap")]
    public Vector3 axisSign = new Vector3(-1.0f, -1.0f, -1.0f);
    public Vector3 eulerOffset = Vector3.zero;

    [Header("Manual bone correction")]
    public Vector3 neckWorldEulerOffset = Vector3.zero;
    public Vector3 headWorldEulerOffset = Vector3.zero;

    [Header("Torso/head front correction")]
    public bool useMhrFrontForTorsoHeadTwist = true;
    public bool postAlignTorsoHeadTwistToFront = true;
    public bool flipTorsoFront = false;
    public bool flipHeadFront = false;
    public Vector3 torsoUnityFrontLocalAxis = Vector3.forward;
    public Vector3 headUnityFrontLocalAxis = Vector3.forward;

    [Header("Pelvis yaw")]
    public bool usePelvisYawFromTorsoFront = false;
    public Transform pelvisYawTransform;
    public string pelvisYawBoneName = "CH_Hips";
    [Range(0.0f, 1.0f)]
    public float pelvisYawWeight = 1.0f;
    public Vector3 pelvisForwardLocalAxis = Vector3.forward;

    [Header("Pred vertices parts")]
    public bool usePredVertexParts = false;
    public bool usePredVertexTorso = false;
    public bool usePredVertexHead = false;
    public bool usePredVertexArms = true;
    public bool usePredVertexLegs = false;

    [Header("Bend normal correction")]
    public bool useMhrBendNormalForLimbTwist = true;
    public bool postAlignLimbTwistToBendNormal = true;
    public bool flipLeftArmBendNormal = true;
    public bool flipRightArmBendNormal = true;
    public bool flipLeftLegBendNormal = true;
    public bool flipRightLegBendNormal = true;
    public Vector3 armTwistLocalAxis = Vector3.forward;
    public Vector3 thighTwistLocalAxis = Vector3.forward;
    public Vector3 shinTwistLocalAxis = Vector3.forward;

    [Header("Rotation stabilization")]
    public bool usePartAxisContinuity = false;
    public bool useRotationContinuity = false;
    public bool smoothRotations = false;
    [Range(0.0f, 1.0f)]
    public float rotationSmoothing = 0.35f;
    public bool resetStabilizationOnFrameJump = true;

    private PoseFrame[] frames = Array.Empty<PoseFrame>();
    private readonly Dictionary<string, Transform> bones = new Dictionary<string, Transform>();
    private readonly Dictionary<string, Vector3> joints = new Dictionary<string, Vector3>();
    private readonly Dictionary<Transform, Vector3> restLocalPositions = new Dictionary<Transform, Vector3>();
    private readonly Dictionary<Transform, Quaternion> restLocalRotations = new Dictionary<Transform, Quaternion>();
    private readonly Dictionary<Transform, Vector3> restLocalScales = new Dictionary<Transform, Vector3>();
    private readonly Dictionary<string, Quaternion> previousBoneWorldRotations = new Dictionary<string, Quaternion>();
    private readonly Dictionary<string, Vector3> previousPartXAxes = new Dictionary<string, Vector3>();
    private readonly Dictionary<string, Vector3> previousPartYAxes = new Dictionary<string, Vector3>();
    private readonly Dictionary<string, Vector3> previousPartZAxes = new Dictionary<string, Vector3>();
    private int lastAppliedFrameIndex = -1;
    private float playbackAccumulator = 0.0f;
    private bool bonesCached = false;
    private readonly List<BoneAim> boneAims = new List<BoneAim>
    {
        new BoneAim { bone = "CH_Spine", endBone = "CH_Chest", fromJoint = "left_hip", toJoint = "neck" },
        new BoneAim { bone = "CH_Neck", endBone = "CH_Head", fromJoint = "neck", toJoint = "nose" },
        new BoneAim { bone = "CH_Uppe_L", endBone = "CH_For_L", fromJoint = "left_shoulder", toJoint = "left_elbow" },
        new BoneAim { bone = "CH_For_L", endBone = "CH_Hand_L", fromJoint = "left_elbow", toJoint = "left_wrist" },
        new BoneAim { bone = "CH_Uppe_R", endBone = "CH_For_R", fromJoint = "right_shoulder", toJoint = "right_elbow" },
        new BoneAim { bone = "CH_For_R", endBone = "CH_Hand_R", fromJoint = "right_elbow", toJoint = "right_wrist" },
        new BoneAim { bone = "CH_Thigh_L", endBone = "CH_Shin_L", fromJoint = "left_hip", toJoint = "left_knee" },
        new BoneAim { bone = "CH_Shin_L", endBone = "CH_Foot_L", fromJoint = "left_knee", toJoint = "left_ankle" },
        new BoneAim { bone = "CH_Thigh_R", endBone = "CH_Shin_R", fromJoint = "right_hip", toJoint = "right_knee" },
        new BoneAim { bone = "CH_Shin_R", endBone = "CH_Foot_R", fromJoint = "right_knee", toJoint = "right_ankle" },
    };

    private void Start()
    {
        if (characterRoot == null)
        {
            Debug.LogError("[MhrPoseJsonlPreview] characterRoot is not assigned.");
            return;
        }

        RebindAnimatorToRestPose();
        CacheBones(characterRoot);
        CacheBoneAims();
        bonesCached = true;
        LoadFrames();

        if (applyOnStart)
        {
            ApplyFrame(frameIndex);
        }
    }

    private void Update()
    {
        if (playFrames)
        {
            TickPlayback();
            return;
        }
        if (applyEveryUpdate)
        {
            ApplyFrame(frameIndex);
        }
    }

    private void TickPlayback()
    {
        if (frames.Length == 0)
        {
            LoadFrames();
        }
        if (frames.Length == 0)
        {
            return;
        }

        float fps = Mathf.Max(0.01f, playbackFps);
        playbackAccumulator += Time.deltaTime * fps;
        int step = Mathf.FloorToInt(playbackAccumulator);
        if (step <= 0)
        {
            return;
        }
        playbackAccumulator -= step;

        int next = frameIndex + step;
        if (loopPlayback)
        {
            next %= frames.Length;
        }
        else
        {
            next = Mathf.Min(next, frames.Length - 1);
            if (next >= frames.Length - 1)
            {
                playFrames = false;
            }
        }

        frameIndex = next;
        ApplyFrame(frameIndex);
    }

    [ContextMenu("Load Frames")]
    public void LoadFrames()
    {
        if (!File.Exists(poseJsonlPath))
        {
            Debug.LogError($"[MhrPoseJsonlPreview] poseJsonlPath not found: {poseJsonlPath}");
            frames = Array.Empty<PoseFrame>();
            return;
        }

        var loaded = new List<PoseFrame>();
        foreach (var line in File.ReadLines(poseJsonlPath))
        {
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }
            loaded.Add(JsonUtility.FromJson<PoseFrame>(line));
        }
        frames = loaded.ToArray();
        Debug.Log($"[MhrPoseJsonlPreview] loaded {frames.Length} frame(s).");
    }

    [ContextMenu("Apply Current Frame")]
    public void ApplyCurrentFrame()
    {
        ApplyFrame(frameIndex);
    }

    [ContextMenu("Capture Current As Rest Pose")]
    public void CaptureCurrentAsRestPose()
    {
        if (characterRoot == null)
        {
            Debug.LogError("[MhrPoseJsonlPreview] characterRoot is not assigned.");
            return;
        }

        CacheBones(characterRoot);
        CacheRestPose();
        CacheBoneAims();
        bonesCached = true;
        Debug.Log("[MhrPoseJsonlPreview] captured current transforms as rest pose.");
    }

    [ContextMenu("Apply And Render PNG")]
    public void ApplyAndRenderPng()
    {
        ApplyFrame(frameIndex);
        RenderPng();
    }

    [ContextMenu("Render All Frames PNG Sequence")]
    public void RenderAllFramesPngSequence()
    {
        if (!Application.isPlaying)
        {
            Debug.LogWarning("[MhrPoseJsonlPreview] Render All Frames PNG Sequence should be run in Play Mode. Immediate editor rendering can capture stale SkinnedMeshRenderer poses.");
            RenderAllFramesPngSequenceImmediate();
            return;
        }

        StartCoroutine(RenderAllFramesPngSequenceCoroutine());
    }

    private IEnumerator RenderAllFramesPngSequenceCoroutine()
    {
        if (frames.Length == 0)
        {
            LoadFrames();
        }
        if (frames.Length == 0)
        {
            Debug.LogWarning("[MhrPoseJsonlPreview] no frames to render.");
            yield break;
        }
        if (string.IsNullOrWhiteSpace(outputPngSequenceDir))
        {
            Debug.LogError("[MhrPoseJsonlPreview] outputPngSequenceDir is empty.");
            yield break;
        }

        Directory.CreateDirectory(outputPngSequenceDir);
        ClearStabilizationState();
        ForceSkinnedMeshRenderersVisibleUpdate();
        for (int i = 0; i < frames.Length; i++)
        {
            frameIndex = i;
            ApplyFrame(i);
            ForceSkinnedMeshRenderersVisibleUpdate();
            yield return null;
            yield return new WaitForEndOfFrame();
            string path = Path.Combine(outputPngSequenceDir, $"{outputPngSequencePrefix}{i:D05}.png");
            RenderPngToPath(path, false);
        }
        Debug.Log($"[MhrPoseJsonlPreview] rendered {frames.Length} PNG frame(s): {outputPngSequenceDir}");
    }

    private void RenderAllFramesPngSequenceImmediate()
    {
        if (frames.Length == 0)
        {
            LoadFrames();
        }
        if (frames.Length == 0 || string.IsNullOrWhiteSpace(outputPngSequenceDir))
        {
            return;
        }

        Directory.CreateDirectory(outputPngSequenceDir);
        ClearStabilizationState();
        ForceSkinnedMeshRenderersVisibleUpdate();
        for (int i = 0; i < frames.Length; i++)
        {
            frameIndex = i;
            ApplyFrame(i);
            ForceSkinnedMeshRenderersVisibleUpdate();
            string path = Path.Combine(outputPngSequenceDir, $"{outputPngSequencePrefix}{i:D05}.png");
            RenderPngToPath(path, false);
        }
        Debug.Log($"[MhrPoseJsonlPreview] rendered {frames.Length} PNG frame(s) immediate: {outputPngSequenceDir}");
    }

    private void ForceSkinnedMeshRenderersVisibleUpdate()
    {
        if (characterRoot == null)
        {
            return;
        }
        foreach (var smr in characterRoot.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            smr.updateWhenOffscreen = true;
        }
        Physics.SyncTransforms();
    }

    [ContextMenu("Play Frames")]
    public void PlayFrames()
    {
        playFrames = true;
        playbackAccumulator = 0.0f;
    }

    [ContextMenu("Stop Frames")]
    public void StopFrames()
    {
        playFrames = false;
        playbackAccumulator = 0.0f;
    }

    [ContextMenu("Restart Playback")]
    public void RestartPlayback()
    {
        frameIndex = 0;
        playbackAccumulator = 0.0f;
        ClearStabilizationState();
        ApplyFrame(frameIndex);
        playFrames = true;
    }

    [ContextMenu("Clear Bone Alignment CSV")]
    public void ClearBoneAlignmentCsv()
    {
        if (string.IsNullOrWhiteSpace(boneAlignmentCsvPath))
        {
            Debug.LogWarning("[MhrPoseJsonlPreview] boneAlignmentCsvPath is empty.");
            return;
        }

        var dir = Path.GetDirectoryName(boneAlignmentCsvPath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }
        File.WriteAllText(boneAlignmentCsvPath, "", System.Text.Encoding.UTF8);
        boneAlignmentCsvHeaderWritten = false;
        Debug.Log($"[MhrPoseJsonlPreview] cleared bone alignment CSV: {boneAlignmentCsvPath}");
    }

    public void ApplyFrame(int index)
    {
        if (!bonesCached)
        {
            if (characterRoot == null)
            {
                Debug.LogError("[MhrPoseJsonlPreview] characterRoot is not assigned.");
                return;
            }
            RebindAnimatorToRestPose();
            CacheBones(characterRoot);
            CacheBoneAims();
            bonesCached = true;
        }

        if (frames.Length == 0)
        {
            LoadFrames();
        }
        if (frames.Length == 0)
        {
            return;
        }

        int clampedIndex = Mathf.Clamp(index, 0, frames.Length - 1);
        if (resetStabilizationOnFrameJump && lastAppliedFrameIndex >= 0 && Mathf.Abs(clampedIndex - lastAppliedFrameIndex) > 1)
        {
            ClearStabilizationState();
        }

        var frame = frames[clampedIndex];
        if (frame.people == null || frame.people.Length <= personIndex)
        {
            Debug.LogWarning("[MhrPoseJsonlPreview] no person at requested index.");
            return;
        }

        var person = frame.people[personIndex];

        ResetBonesToRestPose();
        characterRoot.localScale = Vector3.one * modelScale;
        BuildJointMap(person);
        UpdateDebugMetrics(frame, person);
        ApplyPelvisYawFromTorsoFront(person);

        foreach (var aim in boneAims)
        {
            if (usePredVertexParts && ApplyPredVertexPart(aim, person))
            {
                continue;
            }
            ApplyAim(aim);
        }

        ApplyWorldEulerOffset("CH_Neck", neckWorldEulerOffset);
        ApplyWorldEulerOffset("CH_Head", headWorldEulerOffset);
        UpdateBoneAlignmentDebug(frame, person);
        lastAppliedFrameIndex = clampedIndex;
    }

    private void UpdateDebugMetrics(PoseFrame frame, PosePerson person)
    {
        if (person.debug_angles != null)
        {
            leftElbowDeg = person.debug_angles.left_elbow_deg;
            rightElbowDeg = person.debug_angles.right_elbow_deg;
            leftKneeDeg = person.debug_angles.left_knee_deg;
            rightKneeDeg = person.debug_angles.right_knee_deg;
        }

        if (person.debug_bend != null)
        {
            leftElbowBendNormal = Remap(person.debug_bend.left_elbow_normal);
            rightElbowBendNormal = Remap(person.debug_bend.right_elbow_normal);
            leftKneeBendNormal = Remap(person.debug_bend.left_knee_normal);
            rightKneeBendNormal = Remap(person.debug_bend.right_knee_normal);
        }

        if (logDebugMetricsOnApply)
        {
            Debug.Log(
                $"[MhrPoseJsonlPreview] frame={frame.frame} " +
                $"left_elbow={leftElbowDeg:F1} right_elbow={rightElbowDeg:F1} " +
                $"left_knee={leftKneeDeg:F1} right_knee={rightKneeDeg:F1} " +
                $"left_elbow_normal={leftElbowBendNormal} right_elbow_normal={rightElbowBendNormal}");
        }
    }

    private void ApplyPelvisYawFromTorsoFront(PosePerson person)
    {
        if (!usePelvisYawFromTorsoFront)
        {
            return;
        }

        var pelvis = ResolvePelvisYawTransform();
        var torso = FindPart(person, "torso");
        if (pelvis == null || torso == null || torso.axis_z.sqrMagnitude < 1e-6f || pelvisForwardLocalAxis.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Vector3 up = characterRoot.up;
        Vector3 targetFront = Remap(torso.axis_z).normalized;
        if (flipTorsoFront)
        {
            targetFront = -targetFront;
        }

        Vector3 targetWorld = Vector3.ProjectOnPlane(characterRoot.TransformDirection(targetFront), up).normalized;
        Vector3 currentWorld = Vector3.ProjectOnPlane(pelvis.TransformDirection(pelvisForwardLocalAxis.normalized), up).normalized;
        if (targetWorld.sqrMagnitude < 1e-6f || currentWorld.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Quaternion yaw = Quaternion.FromToRotation(currentWorld, targetWorld);
        yaw = Quaternion.Slerp(Quaternion.identity, yaw, Mathf.Clamp01(pelvisYawWeight));
        pelvis.rotation = yaw * pelvis.rotation;
    }

    private Transform ResolvePelvisYawTransform()
    {
        if (pelvisYawTransform != null)
        {
            return pelvisYawTransform;
        }
        if (!string.IsNullOrWhiteSpace(pelvisYawBoneName) && bones.TryGetValue(pelvisYawBoneName, out var named) && named != null)
        {
            pelvisYawTransform = named;
            return pelvisYawTransform;
        }

        string[] candidates = { "CH_Hips", "CH_Hip", "CH_Pelvis", "CH_Waist", "CH_Base", "CH_ROOT", "CH_Root" };
        foreach (var candidate in candidates)
        {
            if (bones.TryGetValue(candidate, out var bone) && bone != null)
            {
                pelvisYawTransform = bone;
                pelvisYawBoneName = candidate;
                Debug.Log($"[MhrPoseJsonlPreview] pelvisYawTransform auto assigned: {candidate}");
                return pelvisYawTransform;
            }
        }
        return null;
    }

    private void UpdateBoneAlignmentDebug(PoseFrame frame, PosePerson person)
    {
        var rows = new List<BoneAlignmentDebug>();
        foreach (var aim in boneAims)
        {
            if (aim.boneTransform == null || aim.endTransform == null)
            {
                continue;
            }

            if (!TryGetAimTargetWorldDirection(aim, person, out var targetWorldDirection, out var targetSource))
            {
                continue;
            }

            Vector3 unityWorldDirection = (aim.endTransform.position - aim.boneTransform.position).normalized;
            if (unityWorldDirection.sqrMagnitude < 1e-6f)
            {
                continue;
            }

            var row = new BoneAlignmentDebug
            {
                bone = aim.bone,
                endBone = aim.endBone,
                targetSource = targetSource,
                bendNormalFlipped = ShouldFlipBendNormal(PartNameForBone(aim.bone)),
                usesMhrBendNormalForTwist = useMhrBendNormalForLimbTwist &&
                    PartNameForBone(aim.bone) != null && !IsTorsoOrHeadPart(PartNameForBone(aim.bone)),
                usesMhrFrontForTwist = useMhrFrontForTorsoHeadTwist && IsTorsoOrHeadPart(PartNameForBone(aim.bone)),
                directionErrorDeg = Vector3.Angle(targetWorldDirection, unityWorldDirection),
                mhrTargetDirection = characterRoot.InverseTransformDirection(targetWorldDirection).normalized,
                unityFinalDirection = characterRoot.InverseTransformDirection(unityWorldDirection).normalized,
                localEulerAngles = NormalizeEuler(aim.boneTransform.localEulerAngles),
                worldEulerAngles = NormalizeEuler(aim.boneTransform.eulerAngles),
                axisSignUsed = axisSign,
                remapEulerOffset = eulerOffset,
                correctionEuler = CorrectionEulerForBone(aim.bone),
                bendNormalErrorDeg = -1.0f,
                frontErrorDeg = -1.0f,
                twistAxisErrorDeg = -1.0f,
                twistLocalAxis = TwistLocalAxisForPart(PartNameForBone(aim.bone)),
            };

            if (TryGetFrontDirectionsForBone(aim, person, out var mhrFront, out var unityFront))
            {
                row.mhrFrontDirection = characterRoot.InverseTransformDirection(mhrFront).normalized;
                row.unityFrontDirection = characterRoot.InverseTransformDirection(unityFront).normalized;
                row.frontErrorDeg = Vector3.Angle(mhrFront, unityFront);
            }

            if (TryGetBendNormalsForBone(aim.bone, out var mhrNormal, out var unityNormal))
            {
                row.mhrBendNormal = characterRoot.InverseTransformDirection(mhrNormal).normalized;
                row.unityBendNormal = characterRoot.InverseTransformDirection(unityNormal).normalized;
                row.bendNormalErrorDeg = Vector3.Angle(mhrNormal, unityNormal);
                if (TryGetProjectedBoneLocalAxisWorld(aim, row.twistLocalAxis, out var twistWorldAxis))
                {
                    row.twistAxisErrorDeg = Vector3.Angle(
                        ProjectPerpendicular(mhrNormal, unityWorldDirection),
                        twistWorldAxis);
                }
            }

            rows.Add(row);
        }

        boneAlignmentDebug = rows.ToArray();
        WriteBoneAlignmentCsv(frame, boneAlignmentDebug);
        if (logBoneAlignmentOnApply)
        {
            foreach (var row in boneAlignmentDebug)
            {
                Debug.Log(
                    $"[MhrPoseJsonlPreview] align frame={frame.frame} bone={row.bone}->{row.endBone} " +
                    $"source={row.targetSource} dirErr={row.directionErrorDeg:F1}deg " +
                    $"frontErr={row.frontErrorDeg:F1}deg " +
                    $"bendErr={row.bendNormalErrorDeg:F1}deg flip={row.bendNormalFlipped} " +
                    $"twistErr={row.twistAxisErrorDeg:F1}deg " +
                    $"mhrTwist={row.usesMhrBendNormalForTwist} mhrFront={row.usesMhrFrontForTwist} " +
                    $"localEuler={row.localEulerAngles} " +
                    $"corrEuler={row.correctionEuler}");
            }
        }
    }

    private bool TryGetAimTargetWorldDirection(BoneAim aim, PosePerson person, out Vector3 targetWorldDirection, out string targetSource)
    {
        string partName = usePredVertexParts ? PartNameForBone(aim.bone) : null;
        if (partName != null)
        {
            var part = FindPart(person, partName);
            if (part != null && part.axis_y.sqrMagnitude > 1e-6f)
            {
                Vector3 targetY = Remap(part.axis_y).normalized;
                targetWorldDirection = characterRoot.TransformDirection(targetY).normalized;
                targetSource = $"part:{partName}";
                return true;
            }
        }

        if (joints.TryGetValue(aim.fromJoint, out var a) && joints.TryGetValue(aim.toJoint, out var b))
        {
            Vector3 target = (b - a).normalized;
            if (target.sqrMagnitude > 1e-6f)
            {
                targetWorldDirection = characterRoot.TransformDirection(target).normalized;
                targetSource = $"joints:{aim.fromJoint}->{aim.toJoint}";
                return true;
            }
        }

        targetWorldDirection = Vector3.zero;
        targetSource = "";
        return false;
    }

    private void WriteBoneAlignmentCsv(PoseFrame frame, BoneAlignmentDebug[] rows)
    {
        if (!writeBoneAlignmentCsv || rows == null || rows.Length == 0 || string.IsNullOrWhiteSpace(boneAlignmentCsvPath))
        {
            return;
        }

        var dir = Path.GetDirectoryName(boneAlignmentCsvPath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        bool fileHasContent = File.Exists(boneAlignmentCsvPath) && new FileInfo(boneAlignmentCsvPath).Length > 0;
        bool append = appendBoneAlignmentCsv || boneAlignmentCsvHeaderWritten || fileHasContent;
        using (var writer = new StreamWriter(boneAlignmentCsvPath, append, System.Text.Encoding.UTF8))
        {
            if (!append)
            {
                writer.WriteLine(
                    "frame,bone,endBone,targetSource,dirErrDeg,frontErrDeg,bendErrDeg,twistErrDeg," +
                    "bendFlipped,mhrTwist,mhrFront,usePartAxisContinuity,useRotationContinuity,smoothRotations," +
                    "localEulerX,localEulerY,localEulerZ,worldEulerX,worldEulerY,worldEulerZ," +
                    "mhrTargetX,mhrTargetY,mhrTargetZ,unityFinalX,unityFinalY,unityFinalZ," +
                    "mhrFrontX,mhrFrontY,mhrFrontZ,unityFrontX,unityFrontY,unityFrontZ," +
                    "mhrBendX,mhrBendY,mhrBendZ,unityBendX,unityBendY,unityBendZ," +
                    "twistAxisX,twistAxisY,twistAxisZ,axisSignX,axisSignY,axisSignZ");
                boneAlignmentCsvHeaderWritten = true;
            }

            foreach (var row in rows)
            {
                writer.WriteLine(string.Join(",", new[]
                {
                    I(frame.frame),
                    Csv(row.bone),
                    Csv(row.endBone),
                    Csv(row.targetSource),
                    F(row.directionErrorDeg),
                    F(row.frontErrorDeg),
                    F(row.bendNormalErrorDeg),
                    F(row.twistAxisErrorDeg),
                    B(row.bendNormalFlipped),
                    B(row.usesMhrBendNormalForTwist),
                    B(row.usesMhrFrontForTwist),
                    B(usePartAxisContinuity),
                    B(useRotationContinuity),
                    B(smoothRotations),
                    V(row.localEulerAngles.x), V(row.localEulerAngles.y), V(row.localEulerAngles.z),
                    V(row.worldEulerAngles.x), V(row.worldEulerAngles.y), V(row.worldEulerAngles.z),
                    V(row.mhrTargetDirection.x), V(row.mhrTargetDirection.y), V(row.mhrTargetDirection.z),
                    V(row.unityFinalDirection.x), V(row.unityFinalDirection.y), V(row.unityFinalDirection.z),
                    V(row.mhrFrontDirection.x), V(row.mhrFrontDirection.y), V(row.mhrFrontDirection.z),
                    V(row.unityFrontDirection.x), V(row.unityFrontDirection.y), V(row.unityFrontDirection.z),
                    V(row.mhrBendNormal.x), V(row.mhrBendNormal.y), V(row.mhrBendNormal.z),
                    V(row.unityBendNormal.x), V(row.unityBendNormal.y), V(row.unityBendNormal.z),
                    V(row.twistLocalAxis.x), V(row.twistLocalAxis.y), V(row.twistLocalAxis.z),
                    V(row.axisSignUsed.x), V(row.axisSignUsed.y), V(row.axisSignUsed.z),
                }));
            }
        }
    }

    private static string Csv(string value)
    {
        if (value == null)
        {
            return "";
        }
        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }

    private static string I(int value)
    {
        return value.ToString(CultureInfo.InvariantCulture);
    }

    private static string F(float value)
    {
        return value.ToString("0.###", CultureInfo.InvariantCulture);
    }

    private static string V(float value)
    {
        return value.ToString("0.######", CultureInfo.InvariantCulture);
    }

    private static string B(bool value)
    {
        return value ? "1" : "0";
    }

    private bool TryGetFrontDirectionsForBone(BoneAim aim, PosePerson person, out Vector3 mhrWorldFront, out Vector3 unityWorldFront)
    {
        mhrWorldFront = Vector3.zero;
        unityWorldFront = Vector3.zero;

        string partName = PartNameForBone(aim.bone);
        if (!IsTorsoOrHeadPart(partName))
        {
            return false;
        }

        var part = FindPart(person, partName);
        if (part == null || part.axis_z.sqrMagnitude < 1e-6f || aim.boneTransform == null)
        {
            return false;
        }

        Vector3 mhrFront = Remap(part.axis_z).normalized;
        if (ShouldFlipFront(partName))
        {
            mhrFront = -mhrFront;
        }
        mhrWorldFront = characterRoot.TransformDirection(mhrFront).normalized;

        Vector3 localAxis = FrontLocalAxisForPart(partName);
        if (localAxis.sqrMagnitude < 1e-6f)
        {
            return false;
        }
        unityWorldFront = aim.boneTransform.TransformDirection(localAxis.normalized).normalized;
        return mhrWorldFront.sqrMagnitude >= 1e-6f && unityWorldFront.sqrMagnitude >= 1e-6f;
    }

    private bool TryGetBendNormalsForBone(string boneName, out Vector3 mhrWorldNormal, out Vector3 unityWorldNormal)
    {
        switch (boneName)
        {
            case "CH_Uppe_L":
            case "CH_For_L":
                return TryGetBendNormals("left_shoulder", "left_elbow", "left_wrist",
                    "CH_Uppe_L", "CH_For_L", "CH_Hand_L", leftElbowBendNormal,
                    out mhrWorldNormal, out unityWorldNormal);
            case "CH_Uppe_R":
            case "CH_For_R":
                return TryGetBendNormals("right_shoulder", "right_elbow", "right_wrist",
                    "CH_Uppe_R", "CH_For_R", "CH_Hand_R", rightElbowBendNormal,
                    out mhrWorldNormal, out unityWorldNormal);
            case "CH_Thigh_L":
            case "CH_Shin_L":
                return TryGetBendNormals("left_hip", "left_knee", "left_ankle",
                    "CH_Thigh_L", "CH_Shin_L", "CH_Foot_L", leftKneeBendNormal,
                    out mhrWorldNormal, out unityWorldNormal);
            case "CH_Thigh_R":
            case "CH_Shin_R":
                return TryGetBendNormals("right_hip", "right_knee", "right_ankle",
                    "CH_Thigh_R", "CH_Shin_R", "CH_Foot_R", rightKneeBendNormal,
                    out mhrWorldNormal, out unityWorldNormal);
            default:
                mhrWorldNormal = Vector3.zero;
                unityWorldNormal = Vector3.zero;
                return false;
        }
    }

    private bool TryGetBendNormals(string rootJoint, string midJoint, string tipJoint,
                                   string rootBone, string midBone, string tipBone,
                                   Vector3 mhrNormal,
                                   out Vector3 mhrWorldNormal, out Vector3 unityWorldNormal)
    {
        mhrWorldNormal = Vector3.zero;
        unityWorldNormal = Vector3.zero;

        if (mhrNormal.sqrMagnitude < 1e-6f)
        {
            if (!joints.TryGetValue(rootJoint, out var a) ||
                !joints.TryGetValue(midJoint, out var b) ||
                !joints.TryGetValue(tipJoint, out var c))
            {
                return false;
            }
            mhrNormal = Vector3.Cross(a - b, c - b).normalized;
        }
        if (mhrNormal.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        if (!bones.TryGetValue(rootBone, out var root) ||
            !bones.TryGetValue(midBone, out var mid) ||
            !bones.TryGetValue(tipBone, out var tip) ||
            root == null || mid == null || tip == null)
        {
            return false;
        }

        Vector3 unityNormal = Vector3.Cross(root.position - mid.position, tip.position - mid.position).normalized;
        if (unityNormal.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        mhrWorldNormal = characterRoot.TransformDirection(mhrNormal.normalized).normalized;
        unityWorldNormal = unityNormal;
        return true;
    }

    private Vector3 CorrectionEulerForBone(string boneName)
    {
        switch (boneName)
        {
            case "CH_Neck":
                return neckWorldEulerOffset;
            case "CH_Head":
                return headWorldEulerOffset;
            default:
                return Vector3.zero;
        }
    }

    private static Vector3 NormalizeEuler(Vector3 euler)
    {
        return new Vector3(NormalizeEulerAngle(euler.x), NormalizeEulerAngle(euler.y), NormalizeEulerAngle(euler.z));
    }

    private static float NormalizeEulerAngle(float angle)
    {
        angle %= 360.0f;
        if (angle > 180.0f)
        {
            angle -= 360.0f;
        }
        if (angle < -180.0f)
        {
            angle += 360.0f;
        }
        return angle;
    }

    [ContextMenu("Clear Stabilization State")]
    public void ClearStabilizationState()
    {
        previousBoneWorldRotations.Clear();
        previousPartXAxes.Clear();
        previousPartYAxes.Clear();
        previousPartZAxes.Clear();
        lastAppliedFrameIndex = -1;
        Debug.Log("[MhrPoseJsonlPreview] cleared stabilization state.");
    }

    private void CacheBones(Transform root)
    {
        bones.Clear();
        foreach (var t in root.GetComponentsInChildren<Transform>(true))
        {
            if (!bones.ContainsKey(t.name))
            {
                bones.Add(t.name, t);
            }
        }
        CacheRestPose();
    }

    private void RebindAnimatorToRestPose()
    {
        if (!rebindAnimatorBeforeInitialRestCapture)
        {
            return;
        }
        if (characterAnimator == null && characterRoot != null)
        {
            characterAnimator = characterRoot.GetComponentInChildren<Animator>(true);
        }
        if (characterAnimator == null)
        {
            return;
        }

        bool wasEnabled = characterAnimator.enabled;
        characterAnimator.enabled = true;
        characterAnimator.Rebind();
        characterAnimator.Update(0.0f);
        characterAnimator.enabled = wasEnabled;
    }

    private void CacheRestPose()
    {
        restLocalPositions.Clear();
        restLocalRotations.Clear();
        restLocalScales.Clear();
        foreach (var bone in bones.Values)
        {
            restLocalPositions[bone] = bone.localPosition;
            restLocalRotations[bone] = bone.localRotation;
            restLocalScales[bone] = bone.localScale;
        }
    }

    private void ResetBonesToRestPose()
    {
        foreach (var kvp in restLocalPositions)
        {
            var bone = kvp.Key;
            if (bone == null)
            {
                continue;
            }
            bone.localPosition = kvp.Value;
            if (restLocalRotations.TryGetValue(bone, out var rotation))
            {
                bone.localRotation = rotation;
            }
            if (restLocalScales.TryGetValue(bone, out var scale))
            {
                bone.localScale = scale;
            }
        }
    }

    private void CacheBoneAims()
    {
        foreach (var aim in boneAims)
        {
            bones.TryGetValue(aim.bone, out aim.boneTransform);
            bones.TryGetValue(aim.endBone, out aim.endTransform);
            if (aim.boneTransform == null || aim.endTransform == null)
            {
                Debug.LogWarning($"[MhrPoseJsonlPreview] missing bone mapping: {aim.bone} -> {aim.endBone}");
                continue;
            }
            aim.restWorldRotation = aim.boneTransform.rotation;
            aim.restDirectionWorld = (aim.endTransform.position - aim.boneTransform.position).normalized;
            aim.restBasisWorldRotation = BuildBasisRotation(
                aim.restDirectionWorld,
                Vector3.ProjectOnPlane(characterRoot.right, aim.restDirectionWorld)
            );
        }
    }

    private void BuildJointMap(PosePerson person)
    {
        joints.Clear();
        if (person.joint_names == null || person.joint_positions == null)
        {
            return;
        }
        int n = Mathf.Min(person.joint_names.Length, person.joint_positions.Length);
        for (int i = 0; i < n; i++)
        {
            joints[person.joint_names[i]] = Remap(person.joint_positions[i]);
        }
    }

    private Vector3 Remap(Vector3 p)
    {
        var v = new Vector3(p.x * axisSign.x, p.y * axisSign.y, p.z * axisSign.z);
        if (eulerOffset != Vector3.zero)
        {
            v = Quaternion.Euler(eulerOffset) * v;
        }
        return v;
    }

    private void ApplyAim(BoneAim aim)
    {
        if (aim.boneTransform == null || aim.endTransform == null)
        {
            return;
        }
        if (!joints.TryGetValue(aim.fromJoint, out var a) || !joints.TryGetValue(aim.toJoint, out var b))
        {
            return;
        }

        Vector3 targetDirection = (b - a).normalized;
        if (targetDirection.sqrMagnitude < 1e-6f || aim.restDirectionWorld.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Quaternion delta = Quaternion.FromToRotation(aim.restDirectionWorld, characterRoot.TransformDirection(targetDirection));
        ApplyBoneWorldRotation(aim, delta * aim.restWorldRotation);
    }

    private bool ApplyPredVertexPart(BoneAim aim, PosePerson person)
    {
        string partName = PartNameForBone(aim.bone);
        if (partName == null)
        {
            return false;
        }
        if (aim.boneTransform == null || aim.restDirectionWorld.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        var part = FindPart(person, partName);
        if (part == null || part.axis_y.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        Vector3 targetY = Remap(part.axis_y).normalized;
        Vector3 targetX = Remap(part.axis_x).normalized;
        if (useMhrFrontForTorsoHeadTwist && TryBuildXFromPartFront(partName, part, targetY, out var frontBasedX))
        {
            targetX = frontBasedX;
        }
        else if (useMhrBendNormalForLimbTwist && TryBuildXFromBendNormal(partName, targetY, out var bendBasedX))
        {
            targetX = bendBasedX;
        }
        targetX = Vector3.ProjectOnPlane(targetX, targetY).normalized;
        if (targetX.sqrMagnitude < 1e-6f)
        {
            targetX = Vector3.ProjectOnPlane(characterRoot.right, targetY).normalized;
        }
        StabilizePartAxes(partName, ref targetX, ref targetY);
        if (!useMhrBendNormalForLimbTwist && ShouldFlipBendNormal(partName))
        {
            targetX = -targetX;
        }
        Quaternion targetBasis = BuildBasisRotation(
            characterRoot.TransformDirection(targetY),
            characterRoot.TransformDirection(targetX)
        );
        Quaternion delta = targetBasis * Quaternion.Inverse(aim.restBasisWorldRotation);
        ApplyBoneWorldRotation(aim, delta * aim.restWorldRotation);
        if (postAlignTorsoHeadTwistToFront)
        {
            PostAlignTorsoHeadTwist(aim, partName, part);
        }
        if (postAlignLimbTwistToBendNormal)
        {
            PostAlignLimbTwist(aim, partName);
        }
        return true;
    }

    private void PostAlignTorsoHeadTwist(BoneAim aim, string partName, PosePart part)
    {
        if (!IsTorsoOrHeadPart(partName) || part == null || part.axis_z.sqrMagnitude < 1e-6f ||
            aim.boneTransform == null || aim.endTransform == null)
        {
            return;
        }

        Vector3 boneDir = (aim.endTransform.position - aim.boneTransform.position).normalized;
        if (boneDir.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Vector3 targetFront = Remap(part.axis_z).normalized;
        if (ShouldFlipFront(partName))
        {
            targetFront = -targetFront;
        }
        StabilizePartZAxis(partName, ref targetFront);

        Vector3 targetWorld = characterRoot.TransformDirection(targetFront).normalized;
        targetWorld = ProjectPerpendicular(targetWorld, boneDir);
        if (targetWorld.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Vector3 localAxis = FrontLocalAxisForPart(partName);
        Vector3 currentWorld = ProjectPerpendicular(aim.boneTransform.TransformDirection(localAxis.normalized), boneDir);
        if (currentWorld.sqrMagnitude < 1e-6f)
        {
            return;
        }

        float angle = Vector3.SignedAngle(currentWorld, targetWorld, boneDir);
        aim.boneTransform.rotation = Quaternion.AngleAxis(angle, boneDir) * aim.boneTransform.rotation;
        previousBoneWorldRotations[aim.bone] = aim.boneTransform.rotation;
    }

    private void PostAlignLimbTwist(BoneAim aim, string partName)
    {
        if (aim.boneTransform == null || aim.endTransform == null || !TryGetLocalBendNormalForPart(partName, out var bendNormal))
        {
            return;
        }

        Vector3 boneDir = (aim.endTransform.position - aim.boneTransform.position).normalized;
        if (boneDir.sqrMagnitude < 1e-6f)
        {
            return;
        }

        if (ShouldFlipBendNormal(partName))
        {
            bendNormal = -bendNormal;
        }
        Vector3 targetWorld = characterRoot.TransformDirection(bendNormal.normalized).normalized;
        targetWorld = ProjectPerpendicular(targetWorld, boneDir);
        if (targetWorld.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Vector3 localAxis = TwistLocalAxisForPart(partName);
        if (!TryGetProjectedBoneLocalAxisWorld(aim, localAxis, out var currentWorld))
        {
            return;
        }

        float angle = Vector3.SignedAngle(currentWorld, targetWorld, boneDir);
        aim.boneTransform.rotation = Quaternion.AngleAxis(angle, boneDir) * aim.boneTransform.rotation;
        previousBoneWorldRotations[aim.bone] = aim.boneTransform.rotation;
    }

    private bool TryGetProjectedBoneLocalAxisWorld(BoneAim aim, Vector3 localAxis, out Vector3 worldAxis)
    {
        worldAxis = Vector3.zero;
        if (aim.boneTransform == null || aim.endTransform == null || localAxis.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        Vector3 boneDir = (aim.endTransform.position - aim.boneTransform.position).normalized;
        if (boneDir.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        worldAxis = ProjectPerpendicular(aim.boneTransform.TransformDirection(localAxis.normalized), boneDir);
        return worldAxis.sqrMagnitude >= 1e-6f;
    }

    private static Vector3 ProjectPerpendicular(Vector3 v, Vector3 normal)
    {
        if (v.sqrMagnitude < 1e-6f || normal.sqrMagnitude < 1e-6f)
        {
            return Vector3.zero;
        }
        return Vector3.ProjectOnPlane(v, normal.normalized).normalized;
    }

    private bool TryBuildXFromPartFront(string partName, PosePart part, Vector3 targetY, out Vector3 targetX)
    {
        targetX = Vector3.zero;
        if (!IsTorsoOrHeadPart(partName) || part == null || targetY.sqrMagnitude < 1e-6f || part.axis_z.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        Vector3 targetZ = Remap(part.axis_z).normalized;
        if (ShouldFlipFront(partName))
        {
            targetZ = -targetZ;
        }
        StabilizePartZAxis(partName, ref targetZ);

        targetZ = Vector3.ProjectOnPlane(targetZ, targetY).normalized;
        if (targetZ.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        targetX = Vector3.Cross(targetY.normalized, targetZ).normalized;
        return targetX.sqrMagnitude >= 1e-6f;
    }

    private bool TryBuildXFromBendNormal(string partName, Vector3 targetY, out Vector3 targetX)
    {
        targetX = Vector3.zero;
        if (targetY.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        if (!TryGetLocalBendNormalForPart(partName, out var targetZ))
        {
            return false;
        }
        if (ShouldFlipBendNormal(partName))
        {
            targetZ = -targetZ;
        }

        targetZ = Vector3.ProjectOnPlane(targetZ, targetY).normalized;
        if (targetZ.sqrMagnitude < 1e-6f)
        {
            return false;
        }

        targetX = Vector3.Cross(targetY.normalized, targetZ).normalized;
        return targetX.sqrMagnitude >= 1e-6f;
    }

    private bool TryGetLocalBendNormalForPart(string partName, out Vector3 bendNormal)
    {
        switch (partName)
        {
            case "left_upper_arm":
            case "left_lower_arm":
                bendNormal = leftElbowBendNormal;
                return bendNormal.sqrMagnitude >= 1e-6f;
            case "right_upper_arm":
            case "right_lower_arm":
                bendNormal = rightElbowBendNormal;
                return bendNormal.sqrMagnitude >= 1e-6f;
            case "left_upper_leg":
            case "left_lower_leg":
                bendNormal = leftKneeBendNormal;
                return bendNormal.sqrMagnitude >= 1e-6f;
            case "right_upper_leg":
            case "right_lower_leg":
                bendNormal = rightKneeBendNormal;
                return bendNormal.sqrMagnitude >= 1e-6f;
            default:
                bendNormal = Vector3.zero;
                return false;
        }
    }

    private bool ShouldFlipBendNormal(string partName)
    {
        switch (partName)
        {
            case "left_upper_arm":
            case "left_lower_arm":
                return flipLeftArmBendNormal;
            case "right_upper_arm":
            case "right_lower_arm":
                return flipRightArmBendNormal;
            case "left_upper_leg":
            case "left_lower_leg":
                return flipLeftLegBendNormal;
            case "right_upper_leg":
            case "right_lower_leg":
                return flipRightLegBendNormal;
            default:
                return false;
        }
    }

    private void StabilizePartZAxis(string partName, ref Vector3 targetZ)
    {
        if (!usePartAxisContinuity || targetZ.sqrMagnitude < 1e-6f)
        {
            return;
        }

        targetZ.Normalize();
        if (previousPartZAxes.TryGetValue(partName, out var prevZ) && prevZ.sqrMagnitude > 1e-6f)
        {
            if (Vector3.Dot(targetZ, prevZ) < 0.0f)
            {
                targetZ = -targetZ;
            }
        }
        previousPartZAxes[partName] = targetZ;
    }

    private bool IsTorsoOrHeadPart(string partName)
    {
        return partName == "torso" || partName == "head";
    }

    private bool ShouldFlipFront(string partName)
    {
        switch (partName)
        {
            case "torso":
                return flipTorsoFront;
            case "head":
                return flipHeadFront;
            default:
                return false;
        }
    }

    private Vector3 FrontLocalAxisForPart(string partName)
    {
        switch (partName)
        {
            case "torso":
                return torsoUnityFrontLocalAxis;
            case "head":
                return headUnityFrontLocalAxis;
            default:
                return Vector3.forward;
        }
    }

    private Vector3 TwistLocalAxisForPart(string partName)
    {
        switch (partName)
        {
            case "left_upper_arm":
            case "left_lower_arm":
            case "right_upper_arm":
            case "right_lower_arm":
                return armTwistLocalAxis;
            case "left_upper_leg":
            case "right_upper_leg":
                return thighTwistLocalAxis;
            case "left_lower_leg":
            case "right_lower_leg":
                return shinTwistLocalAxis;
            default:
                return Vector3.forward;
        }
    }

    private void StabilizePartAxes(string partName, ref Vector3 targetX, ref Vector3 targetY)
    {
        if (!usePartAxisContinuity)
        {
            return;
        }
        if (targetX.sqrMagnitude < 1e-6f || targetY.sqrMagnitude < 1e-6f)
        {
            return;
        }

        targetX.Normalize();
        targetY.Normalize();

        if (previousPartYAxes.TryGetValue(partName, out var prevY) && prevY.sqrMagnitude > 1e-6f)
        {
            if (Vector3.Dot(targetY, prevY) < 0.0f)
            {
                targetY = -targetY;
            }
        }
        if (previousPartXAxes.TryGetValue(partName, out var prevX) && prevX.sqrMagnitude > 1e-6f)
        {
            if (Vector3.Dot(targetX, prevX) < 0.0f)
            {
                targetX = -targetX;
            }
        }

        previousPartXAxes[partName] = targetX;
        previousPartYAxes[partName] = targetY;
    }

    private void ApplyBoneWorldRotation(BoneAim aim, Quaternion targetWorldRotation)
    {
        if (aim.boneTransform == null)
        {
            return;
        }

        targetWorldRotation = NormalizeQuaternion(targetWorldRotation);

        if (previousBoneWorldRotations.TryGetValue(aim.bone, out var previous))
        {
            if (useRotationContinuity && Quaternion.Dot(previous, targetWorldRotation) < 0.0f)
            {
                targetWorldRotation = NegateQuaternion(targetWorldRotation);
            }
            if (smoothRotations)
            {
                targetWorldRotation = Quaternion.Slerp(previous, targetWorldRotation, Mathf.Clamp01(rotationSmoothing));
            }
        }

        aim.boneTransform.rotation = targetWorldRotation;
        previousBoneWorldRotations[aim.bone] = aim.boneTransform.rotation;
    }

    private static Quaternion NegateQuaternion(Quaternion q)
    {
        return new Quaternion(-q.x, -q.y, -q.z, -q.w);
    }

    private static Quaternion NormalizeQuaternion(Quaternion q)
    {
        float mag = Mathf.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (mag < 1e-6f)
        {
            return Quaternion.identity;
        }
        return new Quaternion(q.x / mag, q.y / mag, q.z / mag, q.w / mag);
    }

    private Quaternion BuildBasisRotation(Vector3 yAxis, Vector3 xHint)
    {
        Vector3 y = yAxis.normalized;
        if (y.sqrMagnitude < 1e-6f)
        {
            y = Vector3.up;
        }
        Vector3 x = Vector3.ProjectOnPlane(xHint, y).normalized;
        if (x.sqrMagnitude < 1e-6f)
        {
            x = Vector3.ProjectOnPlane(characterRoot.right, y).normalized;
        }
        if (x.sqrMagnitude < 1e-6f)
        {
            x = Vector3.right;
        }
        Vector3 z = Vector3.Cross(x, y).normalized;
        if (z.sqrMagnitude < 1e-6f)
        {
            z = Vector3.forward;
        }
        return Quaternion.LookRotation(z, y);
    }

    private string PartNameForBone(string boneName)
    {
        switch (boneName)
        {
            case "CH_Spine":
            case "CH_Chest":
                return usePredVertexTorso ? "torso" : null;
            case "CH_Neck":
            case "CH_Head":
                return usePredVertexHead ? "head" : null;
            case "CH_Uppe_L":
                return usePredVertexArms ? "left_upper_arm" : null;
            case "CH_For_L":
                return usePredVertexArms ? "left_lower_arm" : null;
            case "CH_Uppe_R":
                return usePredVertexArms ? "right_upper_arm" : null;
            case "CH_For_R":
                return usePredVertexArms ? "right_lower_arm" : null;
            case "CH_Thigh_L":
                return usePredVertexLegs ? "left_upper_leg" : null;
            case "CH_Shin_L":
                return usePredVertexLegs ? "left_lower_leg" : null;
            case "CH_Thigh_R":
                return usePredVertexLegs ? "right_upper_leg" : null;
            case "CH_Shin_R":
                return usePredVertexLegs ? "right_lower_leg" : null;
            default:
                return null;
        }
    }

    private PosePart FindPart(PosePerson person, string partName)
    {
        if (person.parts == null)
        {
            return null;
        }
        foreach (var part in person.parts)
        {
            if (part != null && part.name == partName)
            {
                return part;
            }
        }
        return null;
    }

    private void ApplyWorldEulerOffset(string boneName, Vector3 offset)
    {
        if (offset == Vector3.zero)
        {
            return;
        }
        if (!bones.TryGetValue(boneName, out var bone) || bone == null)
        {
            return;
        }

        bone.rotation = Quaternion.Euler(offset) * bone.rotation;
    }

    public void RenderPng()
    {
        RenderPngToPath(outputPngPath, true);
    }

    private void RenderPngToPath(string path, bool logWrite)
    {
        if (renderCamera == null)
        {
            renderCamera = Camera.main;
        }
        if (renderCamera == null)
        {
            Debug.LogError("[MhrPoseJsonlPreview] renderCamera is not assigned and Camera.main was not found.");
            return;
        }

        var previousTarget = renderCamera.targetTexture;
        var previousClearFlags = renderCamera.clearFlags;
        var previousBackground = renderCamera.backgroundColor;
        var previousCameraPosition = renderCamera.transform.position;
        var previousCameraRotation = renderCamera.transform.rotation;

        int width = 1280;
        int height = 720;
        if (frames.Length > 0)
        {
            var frame = frames[Mathf.Clamp(frameIndex, 0, frames.Length - 1)];
            if (frame.image_width > 0 && frame.image_height > 0)
            {
                width = frame.image_width;
                height = frame.image_height;
            }
        }

        var rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32);
        var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
        try
        {
            renderCamera.targetTexture = rt;
            if (transparentBackground)
            {
                renderCamera.clearFlags = CameraClearFlags.SolidColor;
                renderCamera.backgroundColor = new Color(0, 0, 0, 0);
            }

            ApplyRenderCameraOrbitIfNeeded();
            renderCamera.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            tex.Apply();

            var dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }
            File.WriteAllBytes(path, tex.EncodeToPNG());
            if (logWrite)
            {
                Debug.Log($"[MhrPoseJsonlPreview] wrote PNG: {path}");
            }
        }
        finally
        {
            RenderTexture.active = null;
            renderCamera.targetTexture = previousTarget;
            renderCamera.clearFlags = previousClearFlags;
            renderCamera.backgroundColor = previousBackground;
            renderCamera.transform.position = previousCameraPosition;
            renderCamera.transform.rotation = previousCameraRotation;
            if (Application.isPlaying)
            {
                Destroy(rt);
                Destroy(tex);
            }
            else
            {
                DestroyImmediate(rt);
                DestroyImmediate(tex);
            }
        }
    }

    private void ApplyRenderCameraOrbitIfNeeded()
    {
        if (!orbitRenderCameraAroundModel || renderCamera == null || characterRoot == null || Mathf.Abs(renderCameraOrbitYawDegrees) < 1e-4f)
        {
            return;
        }

        Vector3 target = EstimateCharacterRenderCenter() + renderCameraLookAtOffset;
        Vector3 offset = renderCamera.transform.position - target;
        if (offset.sqrMagnitude < 1e-6f)
        {
            return;
        }

        Vector3 up = characterRoot.up.sqrMagnitude > 1e-6f ? characterRoot.up.normalized : Vector3.up;
        Quaternion yaw = Quaternion.AngleAxis(renderCameraOrbitYawDegrees, up);
        renderCamera.transform.position = target + yaw * offset;
        renderCamera.transform.LookAt(target, up);
    }

    private Vector3 EstimateCharacterRenderCenter()
    {
        var renderers = characterRoot.GetComponentsInChildren<Renderer>(true);
        bool hasBounds = false;
        Bounds bounds = new Bounds(characterRoot.position, Vector3.zero);
        foreach (var renderer in renderers)
        {
            if (renderer == null || !renderer.enabled)
            {
                continue;
            }
            if (!hasBounds)
            {
                bounds = renderer.bounds;
                hasBounds = true;
            }
            else
            {
                bounds.Encapsulate(renderer.bounds);
            }
        }
        return hasBounds ? bounds.center : characterRoot.position;
    }

}
