// Export a small three.js scene to glTF with an installed `three` npm package (read-only use; run.py finds it).
// node three_export.mjs <three folder> <out.gltf>
// Y-up, unlit plane (MeshBasicMaterial), lit box (MeshStandardMaterial, animated), an orthographic and a perspective camera.
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
const T = process.argv[2].replace(/\\/g, '/').replace(/\/?$/, '/');
globalThis.FileReader = class {
  readAsArrayBuffer(blob) { blob.arrayBuffer().then(b => { this.result = b; this.onloadend && this.onloadend(); this.onload && this.onload(); }); }
  readAsDataURL(blob) { blob.arrayBuffer().then(b => { this.result = 'data:' + (blob.type || 'application/octet-stream') + ';base64,' + Buffer.from(b).toString('base64'); this.onloadend && this.onloadend(); this.onload && this.onload(); }); }
};
const THREE = await import(pathToFileURL(T + 'build/three.module.js').href);
const { GLTFExporter } = await import(pathToFileURL(T + 'examples/jsm/exporters/GLTFExporter.js').href);
const scene = new THREE.Scene();
const plane = new THREE.Mesh(new THREE.PlaneGeometry(4, 2), new THREE.MeshBasicMaterial({ color: 0x3a8fd9, name: 'MatPlane' }));
plane.name = 'Plane'; plane.position.set(-4, 1, 0); scene.add(plane);
const box = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.2, 0.5, 0.8, THREE.LinearSRGBColorSpace), name: 'MatBox' }));
box.name = 'Box'; box.position.set(3, -1, 0); scene.add(box);
const ortho = new THREE.OrthographicCamera(-9.6, 9.6, 5.4, -5.4, 0.01, 100); ortho.name = 'CamOrtho'; ortho.position.set(0, 0, 10); scene.add(ortho);
const persp = new THREE.PerspectiveCamera(THREE.MathUtils.radToDeg(2 * Math.atan(5.4 / 10)), 16 / 9, 0.01, 100); persp.name = 'CamPersp'; persp.position.set(0, 0, 10); scene.add(persp);
const q1 = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 4);
const clip = new THREE.AnimationClip('BoxMove', 1, [
  new THREE.VectorKeyframeTrack('Box.position', [0, 1], [3, -1, 0, 5, -1, 0]),
  new THREE.QuaternionKeyframeTrack('Box.quaternion', [0, 1], [0, 0, 0, 1, q1.x, q1.y, q1.z, q1.w]),
]);
const res = await new GLTFExporter().parseAsync(scene, { binary: false, animations: [clip], onlyVisible: true, cameras: true });
fs.writeFileSync(process.argv[3], JSON.stringify(res));
console.log('three r' + THREE.REVISION + ' exported nodes ' + res.nodes.map(n => n.name).join(','));
