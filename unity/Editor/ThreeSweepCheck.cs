// Checks, inside a real Unity editor, that models exported from the 3-Sweep
// app arrive with colliders that work.
//
// From the editor:   Tools > 3-Sweep > Check colliders   (results in the Console)
// From a terminal:   Unity -batchmode -projectPath <project>
//                          -executeMethod ThreeSweep.ThreeSweepCheck.Run -logFile -
//                    (exit code 0 when every check passes)
//
// For every exported model in the project it looks at what the import made
// (one convex Mesh Collider per collider piece, a LOD Group, colliders in
// the same place as the drawn parts), then lets the physics engine run:
// rays are cast at the model, a ball is thrown at it, and the model is
// dropped on a floor as a rigid body. A picture of each model next to its
// colliders is saved in the project's "Checks" folder.
//
// The check works in an empty scene of its own, so nothing else is in the
// way; from the menu, the scenes that were open are opened again afterwards.

using System.Collections.Generic;
using System.IO;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace ThreeSweep
{
    public static class ThreeSweepCheck
    {
        const float Step = 0.01f; // seconds of physics per step
        static int failures;

        /// For -executeMethod: checks every model, then closes Unity.
        public static void Run()
        {
            EditorApplication.Exit(CheckAll() == 0 ? 0 : 1);
        }

        [MenuItem("Tools/3-Sweep/Check colliders")]
        static void RunFromMenu()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                return;
            SceneSetup[] open = EditorSceneManager.GetSceneManagerSetup();
            CheckAll();
            if (open.Length > 0)
                EditorSceneManager.RestoreSceneManagerSetup(open);
        }

        static int CheckAll()
        {
            failures = 0;
            SimulationMode before = Physics.simulationMode;
            Physics.simulationMode = SimulationMode.Script; // physics moves only when Simulate is called
            int models = 0;
            try
            {
                foreach (string guid in AssetDatabase.FindAssets("t:GameObject", new[] { "Assets" }))
                {
                    string path = AssetDatabase.GUIDToAssetPath(guid);
                    string extension = Path.GetExtension(path).ToLowerInvariant();
                    if (extension == ".glb" || extension == ".gltf")
                        continue; // checked through its _physics.prefab
                    GameObject asset = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                    if (asset == null || !ThreeSweepImport.IsExportedModel(asset))
                        continue;
                    models++;
                    Debug.Log("3-Sweep check: " + path);
                    CheckModel(asset, path);
                }
            }
            finally
            {
                Physics.simulationMode = before;
                EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            }
            Expect(models > 0, "found an exported model in the project (" + models + ")");
            Debug.Log(failures == 0
                ? "3-Sweep check: ALL PASSED (" + models + " model(s))"
                : "3-Sweep check: " + failures + " FAILED");
            return failures;
        }

        static void Expect(bool ok, string what)
        {
            if (ok)
                Debug.Log("  PASS  " + what);
            else
                Debug.LogError("  FAIL  " + what);
            if (!ok)
                failures++;
        }

        static void CheckModel(GameObject asset, string path)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            GameObject model = Object.Instantiate(asset);
            model.name = asset.name;
            Physics.SyncTransforms();

            MeshCollider[] colliders = model.GetComponentsInChildren<MeshCollider>();
            Bounds drawn = CheckImport(model, colliders, path);
            Bounds felt = Around(colliders);
            SavePicture(model, colliders, drawn, path);
            CheckRays(drawn);
            CheckThrownBall(drawn, colliders);
            CheckDrop(model, colliders, felt.min.y);
        }

        // What the import script made of the file.
        static Bounds CheckImport(GameObject model, MeshCollider[] colliders, string path)
        {
            var pieces = new List<Transform>();
            foreach (Transform t in model.GetComponentsInChildren<Transform>())
                if (t.name.EndsWith(ThreeSweepImport.ColliderSuffix))
                    pieces.Add(t);
            Expect(colliders.Length > 0 && colliders.Length == pieces.Count,
                   "every collider piece has a Mesh Collider (" + colliders.Length + " of " + pieces.Count + ")");

            bool convex = true, hidden = true;
            foreach (MeshCollider c in colliders)
            {
                convex &= c.convex && c.sharedMesh != null && c.enabled;
                hidden &= c.GetComponent<MeshRenderer>() == null;
            }
            Expect(convex, "the colliders are convex and have their mesh");
            Expect(hidden, "collider pieces are not drawn");

            int inJson = CountInJson(path);
            if (inJson >= 0)
                Expect(inJson == colliders.Length, "as many colliders as in the _colliders.json (" + inJson + ")");

            // Level 0 is what is drawn up close; without levels, every renderer is.
            var full = new List<Renderer>();
            LODGroup group = model.GetComponentInChildren<LODGroup>();
            bool hasLevels = false;
            foreach (MeshRenderer r in model.GetComponentsInChildren<MeshRenderer>())
            {
                hasLevels |= Regex.IsMatch(r.name, @"_LOD\d+$");
                if (!Regex.IsMatch(r.name, @"_LOD[1-9]\d*$"))
                    full.Add(r);
            }
            if (hasLevels)
            {
                Expect(group != null, "the model has a LOD Group");
                if (group != null)
                {
                    LOD[] lods = group.GetLODs();
                    var triangles = new List<long>();
                    bool smaller = lods.Length >= 2;
                    foreach (LOD lod in lods)
                    {
                        long count = 0;
                        foreach (Renderer r in lod.renderers)
                            count += Triangles(r.GetComponent<MeshFilter>().sharedMesh);
                        // A level may equal the one before (a plain box cannot get simpler).
                        smaller &= count > 0 && (triangles.Count == 0 || count <= triangles[triangles.Count - 1]);
                        triangles.Add(count);
                    }
                    smaller = smaller && triangles[triangles.Count - 1] < triangles[0];
                    Expect(smaller, "LOD levels get smaller (" + string.Join(", ", triangles) + " triangles)");

                    Bounds whole = Around(full);
                    float largest = Mathf.Max(whole.size.x, Mathf.Max(whole.size.y, whole.size.z));
                    Expect(Mathf.Abs(group.size - largest) < 0.1f * largest,
                           "the LOD Group is as large as the model (" + group.size.ToString("F3") + " for " +
                           largest.ToString("F3") + ")");
                }
            }

            Bounds drawn = Around(full);
            Bounds felt = Around(colliders);
            Expect(Close(drawn, felt, 0.08f),
                   "the colliders cover the drawn model (drawn " + drawn.size + ", colliders " + felt.size + ")");

            // Part by part: a mirrored or shifted import would show up here.
            int parts = 0, matching = 0;
            foreach (Renderer r in full)
            {
                string part = Regex.Replace(r.name, @"_LOD0$", "");
                var own = new List<MeshCollider>();
                foreach (MeshCollider c in colliders)
                    if (c.name.StartsWith(part + "_col"))
                        own.Add(c);
                if (own.Count == 0)
                    continue;
                parts++;
                if (Close(r.bounds, Around(own), 0.08f))
                    matching++;
                else
                    Debug.LogWarning("  " + part + ": drawn " + r.bounds + ", colliders " + Around(own));
            }
            Expect(parts > 0 && matching == parts,
                   "each part's colliders sit on that part (" + matching + " of " + parts + ")");
            return drawn;
        }

        // Rays from above and from the side must stop at the model. A grid of
        // them is cast, so that gaps between parts (table legs) do not matter.
        static void CheckRays(Bounds drawn)
        {
            const int n = 15;
            int above = 0, beside = 0;
            float top = float.NegativeInfinity, left = float.PositiveInfinity;
            RaycastHit hit;
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    float u = (i + 0.5f) / n, v = (j + 0.5f) / n;
                    float z = Mathf.Lerp(drawn.min.z, drawn.max.z, v);
                    Vector3 from = new Vector3(Mathf.Lerp(drawn.min.x, drawn.max.x, u), drawn.max.y + 1f, z);
                    if (Physics.Raycast(from, Vector3.down, out hit, 10f))
                    {
                        above++;
                        top = Mathf.Max(top, hit.point.y);
                    }
                    from = new Vector3(drawn.min.x - 1f, Mathf.Lerp(drawn.min.y, drawn.max.y, u), z);
                    if (Physics.Raycast(from, Vector3.right, out hit, 10f))
                    {
                        beside++;
                        left = Mathf.Min(left, hit.point.x);
                    }
                }
            }
            float slack = 0.1f * Mathf.Max(drawn.size.x, drawn.size.y);
            Expect(above > 0 && top > drawn.max.y - slack,
                   "rays from above stop at the top (" + above + " of " + n * n + " hit, highest at y = " +
                   top.ToString("F3") + ", model top " + drawn.max.y.ToString("F3") + ")");
            Expect(beside > 0 && left < drawn.min.x + slack && left > drawn.min.x - slack,
                   "rays from the side stop at the surface (" + beside + " of " + n * n + " hit, first at x = " +
                   left.ToString("F3") + ", model side " + drawn.min.x.ToString("F3") + ")");
        }

        // A ball thrown at the standing model must not pass through it. It is
        // aimed at the middle of the largest collider piece. It may bounce back
        // or glance off (a table top seen edge-on), but it cannot end up where
        // it would be with nothing in its way.
        static void CheckThrownBall(Bounds drawn, MeshCollider[] colliders)
        {
            if (colliders.Length == 0)
                return;
            Bounds target = colliders[0].bounds;
            foreach (MeshCollider c in colliders)
                if (Volume(c.bounds) > Volume(target))
                    target = c.bounds;

            GameObject ball = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ball.transform.localScale = Vector3.one * 0.1f;
            Vector3 start = new Vector3(drawn.min.x - 1f, target.center.y, target.center.z);
            ball.transform.position = start;
            Rigidbody body = ball.AddComponent<Rigidbody>();
            body.useGravity = false;
            body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            body.AddForce(Vector3.right * 3f, ForceMode.VelocityChange);
            // Left alone, it would be 3 units further on after 1 second: far past the model.
            for (int i = 0; i < 100; i++)
                Physics.Simulate(Step);
            Vector3 untouched = start + Vector3.right * 3f;
            float off = (ball.transform.position - untouched).magnitude;
            Expect(off > 0.3f, "a thrown ball is stopped or turned aside by the model (it ends " + off.ToString("F2") +
                               " away from where it would be with nothing in its way)");
            Object.DestroyImmediate(ball);
        }

        // As a rigid body, the model must land on a floor and stay on it.
        static void CheckDrop(GameObject model, MeshCollider[] colliders, float lowest)
        {
            GameObject floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
            floor.transform.localScale = new Vector3(20f, 1f, 20f);
            floor.transform.position = new Vector3(0f, -0.5f, 0f); // its top is at y = 0

            float height = 0.5f;
            model.transform.position += Vector3.up * (height - lowest);
            Rigidbody body = model.AddComponent<Rigidbody>();
            Physics.SyncTransforms();
            for (int i = 0; i < 400; i++)
                Physics.Simulate(Step);
            Vector3 before = model.transform.position;
            for (int i = 0; i < 50; i++)
                Physics.Simulate(Step);
            Physics.SyncTransforms();

            float bottom = Around(colliders).min.y;
            Expect(Mathf.Abs(bottom) < 0.03f,
                   "dropped from " + height + " it lands on the floor (lowest point at y = " + bottom.ToString("F3") + ")");
            // Only up and down counts: a round model may keep rolling along the floor.
            float moved = Mathf.Abs(model.transform.position.y - before.y);
            Expect(moved < 0.02f, "and stays there (moved " + moved.ToString("F4") + " up or down in the last half second)");
            Object.DestroyImmediate(body);
            Object.DestroyImmediate(floor);
        }

        // A picture: the model on the left, its colliders in green on the right.
        static void SavePicture(GameObject model, MeshCollider[] colliders, Bounds drawn, string path)
        {
            if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
            {
                Debug.Log("  no picture: Unity was started with -nographics");
                return;
            }
            // The exported model's front faces +Z, so the camera stands there;
            // seen from that side, -X is to the right.
            Vector3 beside = Vector3.left * drawn.size.x * 1.3f;
            var extras = new List<GameObject>();
            Shader shader = Shader.Find("Standard");
            Material green = new Material(shader != null ? shader : Shader.Find("Sprites/Default"));
            green.color = new Color(0.2f, 0.75f, 0.3f);
            foreach (MeshCollider c in colliders)
            {
                var shown = new GameObject(c.name + " (shown)");
                shown.transform.SetPositionAndRotation(c.transform.position + beside, c.transform.rotation);
                shown.transform.localScale = c.transform.lossyScale;
                shown.AddComponent<MeshFilter>().sharedMesh = c.sharedMesh;
                shown.AddComponent<MeshRenderer>().sharedMaterial = green;
                extras.Add(shown);
            }

            var lightObject = new GameObject("Light");
            Light light = lightObject.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.2f;
            lightObject.transform.rotation = Quaternion.Euler(40f, 150f, 0f);
            extras.Add(lightObject);

            var cameraObject = new GameObject("Camera");
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.93f, 0.93f, 0.95f);
            camera.fieldOfView = 30f;
            Vector3 target = drawn.center + beside * 0.5f;
            cameraObject.transform.position = target + new Vector3(0.6f, 0.5f, 4.2f) * Mathf.Max(drawn.size.y, drawn.size.x);
            cameraObject.transform.LookAt(target);
            extras.Add(cameraObject);

            LODGroup group = model.GetComponentInChildren<LODGroup>();
            if (group != null)
                group.ForceLOD(0); // the picture shows the full model, whatever the distance
            var texture = new RenderTexture(1280, 800, 24);
            camera.targetTexture = texture;
            camera.Render();
            if (group != null)
                group.ForceLOD(-1);
            RenderTexture.active = texture;
            var image = new Texture2D(texture.width, texture.height, TextureFormat.RGB24, false);
            image.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0);
            image.Apply();
            RenderTexture.active = null;
            camera.targetTexture = null;

            Directory.CreateDirectory("Checks");
            string file = Path.Combine("Checks", path.Replace('/', '_').Replace(' ', '_') + ".png");
            File.WriteAllBytes(file, image.EncodeToPNG());
            Debug.Log("  picture: " + Path.GetFullPath(file));

            foreach (GameObject extra in extras)
                Object.DestroyImmediate(extra);
            Object.DestroyImmediate(image);
            Object.DestroyImmediate(texture);
            Object.DestroyImmediate(green);
        }

        // Number of colliders in the app's json next to the model, or -1 without one.
        static int CountInJson(string path)
        {
            string stem = path.EndsWith(ThreeSweepImport.PrefabSuffix)
                ? path.Substring(0, path.Length - ThreeSweepImport.PrefabSuffix.Length)
                : Path.ChangeExtension(path, null);
            string json = stem + "_colliders.json";
            if (!File.Exists(json))
                return -1;
            return Regex.Matches(File.ReadAllText(json), "\"part\"\\s*:").Count;
        }

        // Counted without reading the mesh data, which some importers do not keep.
        static long Triangles(Mesh mesh)
        {
            long indices = 0;
            for (int i = 0; i < mesh.subMeshCount; i++)
                indices += mesh.GetIndexCount(i);
            return indices / 3;
        }

        static Bounds Around(IEnumerable<Renderer> renderers)
        {
            var all = new List<Bounds>();
            foreach (Renderer r in renderers)
                all.Add(r.bounds);
            return Around(all);
        }

        static Bounds Around(IEnumerable<MeshCollider> colliders)
        {
            var all = new List<Bounds>();
            foreach (MeshCollider c in colliders)
                all.Add(c.bounds);
            return Around(all);
        }

        static Bounds Around(List<Bounds> all)
        {
            if (all.Count == 0)
                return new Bounds();
            Bounds total = all[0];
            foreach (Bounds b in all)
                total.Encapsulate(b);
            return total;
        }

        static float Volume(Bounds b)
        {
            return b.size.x * b.size.y * b.size.z;
        }

        static bool Close(Bounds a, Bounds b, float tolerance)
        {
            return (a.min - b.min).magnitude < tolerance && (a.max - b.max).magnitude < tolerance;
        }
    }
}
