/**
 * Core Three.js + @pixiv/three-vrm 3D Avatar Engine with vivo-style SLERP Motion Blending,
 * additive NMM facial/head layer, viseme mouthing, breathing/blinking, debug 3D skeleton overlay,
 * live webcam retargeting override, and direct Bone Inspector control.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const SKELETON_LINKS = [
  ['spine', 'chest'],
  ['chest', 'neck'],
  ['neck', 'head'],
  ['chest', 'rightUpperArm'],
  ['rightUpperArm', 'rightLowerArm'],
  ['rightLowerArm', 'rightHand'],
  ['rightHand', 'rightIndexProximal'],
  ['rightIndexProximal', 'rightIndexIntermediate'],
  ['rightIndexIntermediate', 'rightIndexDistal'],
  ['rightHand', 'rightMiddleProximal'],
  ['rightMiddleProximal', 'rightMiddleIntermediate'],
  ['rightMiddleIntermediate', 'rightMiddleDistal'],
  ['rightHand', 'rightRingProximal'],
  ['rightRingProximal', 'rightRingIntermediate'],
  ['rightRingIntermediate', 'rightRingDistal'],
  ['rightHand', 'rightLittleProximal'],
  ['rightLittleProximal', 'rightLittleIntermediate'],
  ['rightLittleIntermediate', 'rightLittleDistal'],
  ['rightHand', 'rightThumbMetacarpal'],
  ['rightThumbMetacarpal', 'rightThumbProximal'],
  ['rightThumbProximal', 'rightThumbDistal'],
  ['chest', 'leftUpperArm'],
  ['leftUpperArm', 'leftLowerArm'],
  ['leftLowerArm', 'leftHand'],
  ['leftHand', 'leftIndexProximal'],
  ['leftIndexProximal', 'leftIndexIntermediate'],
  ['leftIndexIntermediate', 'leftIndexDistal'],
  ['leftHand', 'leftMiddleProximal'],
  ['leftMiddleProximal', 'leftMiddleIntermediate'],
  ['leftMiddleIntermediate', 'leftMiddleDistal'],
  ['leftHand', 'leftRingProximal'],
  ['leftRingProximal', 'leftRingIntermediate'],
  ['leftRingIntermediate', 'leftRingDistal'],
  ['leftHand', 'leftLittleProximal'],
  ['leftLittleProximal', 'leftLittleIntermediate'],
  ['leftLittleIntermediate', 'leftLittleDistal'],
  ['leftHand', 'leftThumbMetacarpal'],
  ['leftThumbMetacarpal', 'leftThumbProximal'],
  ['leftThumbProximal', 'leftThumbDistal'],
];

const ALL_EXPRESSIONS = ['happy', 'angry', 'sad', 'relaxed', 'surprised', 'aa', 'ih', 'ou', 'ee', 'oh', 'blink'];
const VISEME_NAMES = ['aa', 'ih', 'ou', 'ee', 'oh'];

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function quatFromArray(arr) {
  if (!arr || arr.length !== 4) return new THREE.Quaternion();
  return new THREE.Quaternion(arr[0], arr[1], arr[2], arr[3]).normalize();
}

function quatSlerpShortest(a, b, t, out) {
  const bCopy = b.clone();
  if (a.dot(bCopy) < 0) {
    bCopy.set(-bCopy.x, -bCopy.y, -bCopy.z, -bCopy.w);
  }
  out.slerpQuaternions(a, bCopy, t);
  return out;
}

export class SignAvatarEngine {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    this.vrm = null;
    this.vrmVisible = true;
    this.debugSkeletonVisible = false;

    // Playback state
    this.mode = 'idle'; // 'idle' | 'sequence' | 'single_loop' | 'webcam' | 'inspector'
    this.paused = false;
    this.speed = 1.0;
    this.blendDuration = 0.24;

    this.sequence = []; // [{ clip, token }]
    this.seqIndex = 0;
    this.clipTime = 0;
    this.phase = 'play'; // 'blend_in' | 'play' | 'blend_out'
    this.blendTimer = 0;
    this.blendStartBones = {};
    this.blendStartExpr = {};
    this.lastActiveBones = {};
    this.lastActiveExpr = {};
    this.restPose = {};

    // Camera transition state
    this.camTargetGoal = null;
    this.camPosGoal = null;

    // Live overrides
    this.webcamTargetBones = null;
    this.webcamTargetExpr = null;
    this.inspectorBones = null;
    this.inspectorExpr = null;

    // Blink & idle timers
    this.clock = new THREE.Clock();
    this.elapsed = 0;
    this.nextBlinkAt = 2.8;
    this.blinkPhase = -1;
    this.fpsAccum = 0;
    this.fpsFrames = 0;

    // Reusable temp math objects
    this._qTmpA = new THREE.Quaternion();
    this._qTmpB = new THREE.Quaternion();
    this._qTmpC = new THREE.Quaternion();
    this._qNmm = new THREE.Quaternion();
    this._eNmm = new THREE.Euler(0, 0, 0, 'XYZ');
    this._vA = new THREE.Vector3();
    this._vB = new THREE.Vector3();
    this._upVec = new THREE.Vector3(0, 1, 0);

    this._initScene();
    this._initDebugSkeleton();
    this._animate();
  }

  _initScene() {
    this.scene = new THREE.Scene();

    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 600;
    this.camera = new THREE.PerspectiveCamera(30, w / h, 0.1, 20.0);
    this.camera.position.set(0.0, 1.38, 1.55);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0.0, 1.28, 0.0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.45;
    this.controls.maxDistance = 4.2;
    this.controls.update();

    // 3-point studio lighting
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.65);
    keyLight.position.set(1.8, 2.8, 2.5);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
    fillLight.position.set(-2.2, 1.4, 1.2);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x818cf8, 0.85);
    rimLight.position.set(0.0, 2.2, -2.5);
    this.scene.add(rimLight);

    // Subtle floor grid & radial ring
    const grid = new THREE.GridHelper(6, 24, 0x26416d, 0x13223b);
    grid.position.y = 0;
    this.scene.add(grid);

    const ringGeo = new THREE.RingGeometry(0.45, 0.47, 64);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35, side: THREE.DoubleSide });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.002;
    this.scene.add(ring);

    this._onResize = () => {
      const nw = this.container.clientWidth || 800;
      const nh = this.container.clientHeight || 600;
      this.camera.aspect = nw / nh;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(nw, nh);
    };
    window.addEventListener('resize', this._onResize);
  }

  _initDebugSkeleton() {
    this.skeletonGroup = new THREE.Group();
    this.skeletonGroup.visible = false;
    this.scene.add(this.skeletonGroup);

    this.jointMeshes = {};
    this.linkMeshes = [];

    const jointGeo = new THREE.SphereGeometry(0.014, 10, 10);
    const jointMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 0.45 });
    const wristMat = new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x10b981, emissiveIntensity: 0.55 });
    const linkGeo = new THREE.CylinderGeometry(0.006, 0.006, 1.0, 8);
    const linkMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, emissive: 0x1e293b, roughness: 0.35 });

    const jointNames = new Set();
    for (const [a, b] of SKELETON_LINKS) {
      jointNames.add(a);
      jointNames.add(b);
      const mesh = new THREE.Mesh(linkGeo, linkMat);
      mesh.visible = false;
      this.skeletonGroup.add(mesh);
      this.linkMeshes.push({ a, b, mesh });
    }

    for (const name of jointNames) {
      const isMajor = ['rightHand', 'leftHand', 'head', 'rightUpperArm', 'leftUpperArm'].includes(name);
      const mesh = new THREE.Mesh(jointGeo, isMajor ? wristMat : jointMat);
      mesh.scale.setScalar(isMajor ? 1.55 : name.includes('Distal') ? 0.55 : 0.85);
      mesh.visible = false;
      this.skeletonGroup.add(mesh);
      this.jointMeshes[name] = mesh;
    }
  }

  async loadVRM(url, label = 'Seed-san.vrm') {
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));

    return new Promise((resolve, reject) => {
      loader.load(
        url,
        (gltf) => {
          const vrm = gltf.userData.vrm;
          if (!vrm) {
            reject(new Error('Tệp không chứa dữ liệu VRM hợp lệ.'));
            return;
          }

          if (this.vrm) {
            this.scene.remove(this.vrm.scene);
            VRMUtils.deepDispose(this.vrm.scene);
          }

          const metaVersion = vrm.meta?.metaVersion;
          if (metaVersion === '0') {
            VRMUtils.rotateVRM0(vrm);
          }

          vrm.scene.traverse((obj) => {
            if (obj.isMesh) obj.frustumCulled = false;
          });

          this.vrm = vrm;
          this.vrm.scene.visible = this.vrmVisible;
          this.scene.add(vrm.scene);

          // Center camera smoothly on avatar head/chest height
          this._autoFrameVRM();
          this.applyPoseNow(this.restPose, {});
          this.callbacks.onVRMLoaded?.({ label, metaVersion: metaVersion || '1' });
          resolve(vrm);
        },
        (progress) => {
          if (progress.total > 0) {
            const pct = Math.round((progress.loaded / progress.total) * 100);
            this.callbacks.onVRMLoadProgress?.(pct);
          }
        },
        (err) => {
          this.debugSkeletonVisible = true;
          this.skeletonGroup.visible = true;
          this.callbacks.onVRMError?.(err);
          reject(err);
        }
      );
    });
  }

  _autoFrameVRM() {
    if (!this.vrm) return;
    this.vrm.update(0.0);
    const chest = this.vrm.humanoid?.getNormalizedBoneNode('chest');
    const head = this.vrm.humanoid?.getNormalizedBoneNode('head');
    if (chest && head) {
      chest.getWorldPosition(this._vA);
      head.getWorldPosition(this._vB);
      const midY = (this._vA.y + this._vB.y) * 0.52;
      this.controls.target.set(0, midY, 0);
      this.camera.position.set(0, midY + 0.08, 1.55);
      this.controls.update();
    }
  }

  setRestPose(clip) {
    if (!clip || !clip.frames || !clip.frames.length) return;
    this.restPose = {};
    const bones = clip.frames[0].bones || {};
    for (const [k, q] of Object.entries(bones)) {
      this.restPose[k] = q.slice();
    }
    if (this.mode === 'idle' && this.vrm) {
      this.applyPoseNow(this.restPose, {});
    }
  }

  setVRMVisible(visible) {
    this.vrmVisible = visible;
    if (this.vrm) this.vrm.scene.visible = visible;
  }

  setDebugSkeletonVisible(visible) {
    this.debugSkeletonVisible = visible;
    this.skeletonGroup.visible = visible;
  }

  setCameraPreset(preset) {
    const headPos = new THREE.Vector3(0, 1.50, 0);
    const chestPos = new THREE.Vector3(0, 1.28, 0);
    if (this.vrm) {
      const hNode = this.vrm.humanoid?.getNormalizedBoneNode('head');
      const cNode = this.vrm.humanoid?.getNormalizedBoneNode('chest');
      if (hNode) hNode.getWorldPosition(headPos);
      if (cNode) cNode.getWorldPosition(chestPos);
    }

    const presets = {
      upper: { pos: new THREE.Vector3(0.0, chestPos.y + 0.14, 1.58), target: new THREE.Vector3(0.0, chestPos.y + 0.06, 0.0) },
      right_hand: { pos: new THREE.Vector3(-0.55, chestPos.y + 0.12, 0.92), target: new THREE.Vector3(-0.18, chestPos.y + 0.08, 0.22) },
      angle: { pos: new THREE.Vector3(0.95, chestPos.y + 0.22, 1.38), target: new THREE.Vector3(0.0, chestPos.y + 0.06, 0.05) },
      face: { pos: new THREE.Vector3(0.0, headPos.y + 0.02, 0.72), target: new THREE.Vector3(0.0, headPos.y - 0.02, 0.04) },
    };
    const p = presets[preset] || presets.upper;
    this.camPosGoal = p.pos;
    this.camTargetGoal = p.target;
  }

  _snapshotCurrentBones() {
    const snap = {};
    if (Object.keys(this.lastActiveBones).length > 0) {
      for (const [k, q] of Object.entries(this.lastActiveBones)) {
        snap[k] = q.slice();
      }
      return snap;
    }
    if (this.vrm) {
      for (const [k, q] of Object.entries(this.restPose)) {
        const node = this.vrm.humanoid?.getNormalizedBoneNode(k);
        if (node) {
          snap[k] = [node.quaternion.x, node.quaternion.y, node.quaternion.z, node.quaternion.w];
        } else {
          snap[k] = q.slice();
        }
      }
    }
    return snap;
  }

  playSequence(items) {
    if (!items || items.length === 0) return;
    this.sequence = items;
    this.seqIndex = 0;
    this.clipTime = 0;
    this.paused = false;
    this.mode = 'sequence';
    this.phase = this.blendDuration > 0.005 ? 'blend_in' : 'play';
    this.blendTimer = 0;
    this.blendStartBones = this._snapshotCurrentBones();
    this.blendStartExpr = { ...this.lastActiveExpr };
    this._emitState('SIGNING');
    this.callbacks.onSequenceStep?.(0, this.sequence[0]);
  }

  playSingleLoop(clip, loop = true) {
    if (!clip) return;
    this.sequence = [{ clip, token: { gloss: clip.gloss, display_vi: clip.display_vi, nmm: clip.nmm || [], visemes: [] } }];
    this.seqIndex = 0;
    this.clipTime = 0;
    this.paused = false;
    this.mode = loop ? 'single_loop' : 'sequence';
    this.phase = this.blendDuration > 0.005 ? 'blend_in' : 'play';
    this.blendTimer = 0;
    this.blendStartBones = this._snapshotCurrentBones();
    this.blendStartExpr = { ...this.lastActiveExpr };
    this._emitState('SIGNING');
    this.callbacks.onSequenceStep?.(0, this.sequence[0]);
  }

  replay() {
    if (!this.sequence.length) return;
    if (this.mode === 'single_loop') {
      this.playSingleLoop(this.sequence[0].clip, true);
    } else {
      this.playSequence(this.sequence);
    }
  }

  togglePause() {
    if (this.mode !== 'sequence' && this.mode !== 'single_loop') return false;
    this.paused = !this.paused;
    this._emitState(this.paused ? 'PAUSED' : 'SIGNING');
    return this.paused;
  }

  enterWebcamMode() {
    this.mode = 'webcam';
    this.paused = false;
    this.webcamTargetBones = null;
    this.webcamTargetExpr = null;
    this._emitState('WEBCAM LIVE');
  }

  updateWebcamPose(bones, expressions) {
    if (this.mode !== 'webcam') return;
    this.webcamTargetBones = bones;
    this.webcamTargetExpr = expressions || {};
  }

  exitWebcamMode() {
    if (this.mode === 'webcam') {
      this.mode = 'idle';
      this.webcamTargetBones = null;
      this.webcamTargetExpr = null;
      this._emitState('IDLE');
    }
  }

  enterInspectorMode(bones, expressions) {
    this.mode = 'inspector';
    this.paused = false;
    this.inspectorBones = bones;
    this.inspectorExpr = expressions || {};
    this._emitState('INSPECTOR');
  }

  exitInspectorMode() {
    if (this.mode === 'inspector') {
      this.mode = 'idle';
      this._emitState('IDLE');
    }
  }

  getCurrentPoseSnapshot() {
    if (!this.vrm) return { bones: {}, expressions: {} };
    const bones = {};
    const names = new Set([
      ...Object.keys(this.restPose),
      ...SKELETON_LINKS.flat(),
    ]);
    for (const name of names) {
      const node = this.vrm.humanoid?.getNormalizedBoneNode(name);
      if (node) {
        bones[name] = [
          Number(node.quaternion.x.toFixed(6)),
          Number(node.quaternion.y.toFixed(6)),
          Number(node.quaternion.z.toFixed(6)),
          Number(node.quaternion.w.toFixed(6)),
        ];
      }
    }
    const expressions = {};
    if (this.vrm.expressionManager) {
      for (const ex of ALL_EXPRESSIONS) {
        if (ex === 'blink') continue;
        const val = this.vrm.expressionManager.getValue(ex);
        if (typeof val === 'number' && val > 0.005) {
          expressions[ex] = Number(val.toFixed(3));
        }
      }
    }
    return { bones, expressions };
  }

  _emitState(state) {
    this.callbacks.onStateChange?.(state);
  }

  _sampleClipAt(clip, t) {
    const frames = clip.frames || [];
    if (!frames.length) return { bones: this.restPose, expr: {} };
    if (frames.length === 1 || t <= frames[0].t) {
      return { bones: frames[0].bones || {}, expr: frames[0].expressions || {} };
    }
    const last = frames[frames.length - 1];
    if (t >= last.t) {
      return { bones: last.bones || {}, expr: last.expressions || {} };
    }

    let lo = 0;
    let hi = frames.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= t) lo = mid;
      else hi = mid;
    }

    const f0 = frames[lo];
    const f1 = frames[hi];
    const span = Math.max(f1.t - f0.t, 1e-5);
    const alpha = Math.max(0, Math.min(1, (t - f0.t) / span));

    const bones = {};
    const keys = new Set([...Object.keys(f0.bones || {}), ...Object.keys(f1.bones || {})]);
    for (const k of keys) {
      const q0 = quatFromArray(f0.bones?.[k] || this.restPose[k] || [0, 0, 0, 1]);
      const q1 = quatFromArray(f1.bones?.[k] || this.restPose[k] || [0, 0, 0, 1]);
      quatSlerpShortest(q0, q1, alpha, this._qTmpA);
      bones[k] = [this._qTmpA.x, this._qTmpA.y, this._qTmpA.z, this._qTmpA.w];
    }

    const expr = {};
    const eKeys = new Set([...Object.keys(f0.expressions || {}), ...Object.keys(f1.expressions || {})]);
    for (const ek of eKeys) {
      const v0 = Number(f0.expressions?.[ek] || 0);
      const v1 = Number(f1.expressions?.[ek] || 0);
      expr[ek] = v0 + (v1 - v0) * alpha;
    }

    return { bones, expr };
  }

  _blendPoses(bonesA, bonesB, exprA, exprB, alpha) {
    const bones = {};
    const keys = new Set([...Object.keys(this.restPose), ...Object.keys(bonesA || {}), ...Object.keys(bonesB || {})]);
    for (const k of keys) {
      const qa = quatFromArray(bonesA?.[k] || this.restPose[k] || [0, 0, 0, 1]);
      const qb = quatFromArray(bonesB?.[k] || this.restPose[k] || [0, 0, 0, 1]);
      quatSlerpShortest(qa, qb, alpha, this._qTmpA);
      bones[k] = [this._qTmpA.x, this._qTmpA.y, this._qTmpA.z, this._qTmpA.w];
    }

    const expr = {};
    const eKeys = new Set([...Object.keys(exprA || {}), ...Object.keys(exprB || {})]);
    for (const ek of eKeys) {
      const v0 = Number(exprA?.[ek] || 0);
      const v1 = Number(exprB?.[ek] || 0);
      expr[ek] = v0 + (v1 - v0) * alpha;
    }
    return { bones, expr };
  }

  _applyNMMLayer(bones, expr, token, progress) {
    if (!token) return;
    const nmmTags = token.nmm || [];
    const env = Math.sin(Math.min(1, Math.max(0, progress)) * Math.PI);

    let addYaw = 0;
    let addPitch = 0;
    let addRoll = 0;

    if (nmmTags.includes('SHAKE')) {
      addYaw += Math.sin(progress * Math.PI * 5.2) * 0.25 * Math.max(0.25, env);
      expr.angry = Math.max(expr.angry || 0, 0.25 * env);
      expr.sad = Math.max(expr.sad || 0, 0.14 * env);
    }
    if (nmmTags.includes('BROW_UP')) {
      expr.surprised = Math.max(expr.surprised || 0, 0.56 * env);
      addPitch += 0.08 * env;
    }
    if (nmmTags.includes('BROW_DOWN')) {
      expr.angry = Math.max(expr.angry || 0, 0.48 * env);
      addRoll += 0.04 * env;
    }
    if (nmmTags.includes('SMILE')) {
      expr.happy = Math.max(expr.happy || 0, 0.65 * env);
    }
    if (nmmTags.includes('SAD')) {
      expr.sad = Math.max(expr.sad || 0, 0.56 * env);
      addPitch += 0.09 * env;
      addRoll += 0.05 * env;
    }
    if (nmmTags.includes('NOD')) {
      addPitch += Math.sin(progress * Math.PI * 2.0) * 0.15;
    }

    if (Math.abs(addYaw) > 1e-4 || Math.abs(addPitch) > 1e-4 || Math.abs(addRoll) > 1e-4) {
      this._eNmm.set(addPitch, addYaw, addRoll, 'XYZ');
      this._qNmm.setFromEuler(this._eNmm);
      const baseHead = quatFromArray(bones.head || [0, 0, 0, 1]);
      // Multiply gently so shake/nod stays additive over clip head pose
      this._qTmpC.multiplyQuaternions(baseHead, this._qNmm).normalize();
      bones.head = [this._qTmpC.x, this._qTmpC.y, this._qTmpC.z, this._qTmpC.w];
    }

    // Subtle viseme lip-sync synced across the token progress
    const visemes = token.visemes || [];
    if (visemes.length > 0) {
      const idx = Math.min(visemes.length - 1, Math.floor(progress * visemes.length));
      const vName = visemes[idx];
      if (VISEME_NAMES.includes(vName)) {
        const localT = (progress * visemes.length) - idx;
        const pulse = Math.sin(localT * Math.PI) * 0.42;
        expr[vName] = Math.max(expr[vName] || 0, pulse);
      }
    }
  }

  _applyIdleBreathing(bones, t) {
    const breath = Math.sin(t * 1.45) * 0.018;
    this._eNmm.set(breath, 0, 0, 'XYZ');
    this._qNmm.setFromEuler(this._eNmm);
    const chestQ = quatFromArray(bones.chest || [0, 0, 0, 1]);
    this._qTmpC.multiplyQuaternions(chestQ, this._qNmm).normalize();
    bones.chest = [this._qTmpC.x, this._qTmpC.y, this._qTmpC.z, this._qTmpC.w];
  }

  _computeBlink(dt) {
    if (this.elapsed >= this.nextBlinkAt && this.blinkPhase < 0) {
      this.blinkPhase = 0;
    }
    if (this.blinkPhase >= 0) {
      this.blinkPhase += dt * 7.5;
      if (this.blinkPhase >= Math.PI) {
        this.blinkPhase = -1;
        this.nextBlinkAt = this.elapsed + 3.0 + Math.random() * 2.5;
        return 0;
      }
      return Math.sin(this.blinkPhase);
    }
    return 0;
  }

  applyPoseNow(bones, expressions = {}) {
    if (!this.vrm) return;
    for (const [bName, qArr] of Object.entries(bones || {})) {
      const node = this.vrm.humanoid?.getNormalizedBoneNode(bName);
      if (node && qArr && qArr.length === 4) {
        node.quaternion.set(qArr[0], qArr[1], qArr[2], qArr[3]).normalize();
      }
    }
    this.lastActiveBones = bones ? { ...bones } : {};
    this.lastActiveExpr = expressions ? { ...expressions } : {};

    if (this.vrm.expressionManager) {
      for (const name of ALL_EXPRESSIONS) {
        try {
          this.vrm.expressionManager.setValue(name, Math.max(0, Math.min(1, Number(expressions[name] || 0))));
        } catch {
          // Ignore expressions absent in a custom VRM
        }
      }
    }
  }

  _updateDebugSkeleton() {
    if (!this.debugSkeletonVisible || !this.vrm) return;
    const humanoid = this.vrm.humanoid;
    if (!humanoid) return;

    const posMap = {};
    for (const [name, mesh] of Object.entries(this.jointMeshes)) {
      const node = humanoid.getNormalizedBoneNode(name);
      if (node) {
        node.getWorldPosition(mesh.position);
        mesh.visible = true;
        posMap[name] = mesh.position;
      } else {
        mesh.visible = false;
      }
    }

    for (const { a, b, mesh } of this.linkMeshes) {
      const pa = posMap[a];
      const pb = posMap[b];
      if (!pa || !pb) {
        mesh.visible = false;
        continue;
      }
      this._vA.subVectors(pb, pa);
      const len = this._vA.length();
      if (len < 1e-4) {
        mesh.visible = false;
        continue;
      }
      mesh.position.copy(pa).addScaledVector(this._vA, 0.5);
      mesh.scale.set(1, len, 1);
      mesh.quaternion.setFromUnitVectors(this._upVec, this._vA.normalize());
      mesh.visible = true;
    }
  }

  _stepPlayback(dt) {
    let bones = { ...this.restPose };
    let expr = {};

    if (this.mode === 'webcam') {
      if (this.webcamTargetBones) {
        bones = this.webcamTargetBones;
        expr = { ...(this.webcamTargetExpr || {}) };
      } else {
        this._applyIdleBreathing(bones, this.elapsed);
      }
    } else if (this.mode === 'inspector') {
      bones = this.inspectorBones || bones;
      expr = { ...(this.inspectorExpr || {}) };
    } else if ((this.mode === 'sequence' || this.mode === 'single_loop') && this.sequence.length > 0) {
      const item = this.sequence[this.seqIndex];
      const clip = item.clip;
      const durScale = Number(item.token?.duration_scale || 1.0);
      const clipDur = Math.max((clip.duration || 1.0) * durScale, 0.35);
      const effectiveSpeed = this.speed;

      if (!this.paused) {
        if (this.phase === 'blend_in') {
          this.blendTimer += dt;
        } else if (this.phase === 'play') {
          this.clipTime += dt * effectiveSpeed;
        } else if (this.phase === 'blend_out') {
          this.blendTimer += dt;
        }
      }

      if (this.phase === 'blend_in') {
        const bd = Math.max(this.blendDuration, 0.01);
        const alpha = easeInOutCubic(Math.min(1, this.blendTimer / bd));
        const target = this._sampleClipAt(clip, 0);
        const blended = this._blendPoses(this.blendStartBones, target.bones, this.blendStartExpr, target.expr, alpha);
        bones = blended.bones;
        expr = blended.expr;
        this._emitState('SLERP BLENDING');
        this.callbacks.onProgress?.(0, item);

        if (this.blendTimer >= bd) {
          this.phase = 'play';
          this.clipTime = 0;
          this._emitState('SIGNING');
        }
      } else if (this.phase === 'play') {
        const normProgress = Math.min(1, this.clipTime / clipDur);
        const srcDur = clip.frames?.[clip.frames.length - 1]?.t ?? clip.duration ?? 1.0;
        const sampled = this._sampleClipAt(clip, normProgress * srcDur);
        bones = sampled.bones;
        expr = sampled.expr;
        this._applyNMMLayer(bones, expr, item.token, normProgress);
        this.callbacks.onProgress?.(normProgress, item);

        if (this.clipTime >= clipDur) {
          if (this.mode === 'single_loop') {
            this.blendStartBones = { ...bones };
            this.blendStartExpr = { ...expr };
            this.clipTime = 0;
            if (this.blendDuration > 0.01) {
              this.phase = 'blend_in';
              this.blendTimer = 0;
            }
          } else if (this.seqIndex + 1 < this.sequence.length) {
            this.blendStartBones = { ...bones };
            this.blendStartExpr = { ...expr };
            this.seqIndex += 1;
            this.clipTime = 0;
            this.callbacks.onSequenceStep?.(this.seqIndex, this.sequence[this.seqIndex]);
            if (this.blendDuration > 0.01) {
              this.phase = 'blend_in';
              this.blendTimer = 0;
            }
          } else {
            this.blendStartBones = { ...bones };
            this.blendStartExpr = { ...expr };
            this.phase = 'blend_out';
            this.blendTimer = 0;
          }
        }
      } else if (this.phase === 'blend_out') {
        const bd = Math.max(this.blendDuration, 0.18);
        const alpha = easeInOutCubic(Math.min(1, this.blendTimer / bd));
        const blended = this._blendPoses(this.blendStartBones, this.restPose, this.blendStartExpr, {}, alpha);
        bones = blended.bones;
        expr = blended.expr;
        this._emitState('SLERP BLENDING');
        if (this.blendTimer >= bd) {
          this.mode = 'idle';
          this.callbacks.onSequenceEnd?.();
          this._emitState('IDLE');
        }
      }
    } else {
      this._applyIdleBreathing(bones, this.elapsed);
    }

    // Natural eye blinking on top of everything
    const blinkVal = this._computeBlink(dt);
    if (blinkVal > 0.01 && (expr.happy || 0) < 0.7) {
      expr.blink = Math.max(expr.blink || 0, blinkVal);
    }

    this.applyPoseNow(bones, expr);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = Math.min(this.clock.getDelta(), 0.05);
    this.elapsed += dt;

    // Smooth camera preset transition
    if (this.camPosGoal && this.camTargetGoal) {
      this.camera.position.lerp(this.camPosGoal, Math.min(1, dt * 6));
      this.controls.target.lerp(this.camTargetGoal, Math.min(1, dt * 6));
      if (this.camera.position.distanceTo(this.camPosGoal) < 0.01 && this.controls.target.distanceTo(this.camTargetGoal) < 0.01) {
        this.camPosGoal = null;
        this.camTargetGoal = null;
      }
    }

    this.controls.update();

    if (this.vrm) {
      this._stepPlayback(dt);
      this.vrm.update(dt);
      this._updateDebugSkeleton();
    }

    this.renderer.render(this.scene, this.camera);

    this.fpsAccum += dt;
    this.fpsFrames += 1;
    if (this.fpsAccum >= 0.45) {
      const fps = Math.round(this.fpsFrames / this.fpsAccum);
      this.callbacks.onFPS?.(fps);
      this.fpsAccum = 0;
      this.fpsFrames = 0;
    }
  }
}
