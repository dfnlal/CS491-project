// Makes models exported from the 3-Sweep app ready to use in Unity.
//
// Copy this file into a folder named "Editor" anywhere under Assets. After
// that, every exported model that is added to the project gets:
//
// - a convex Mesh Collider for each object whose name ends in
//   "-convcolonly" (the app's collider pieces), which then stops being drawn;
// - a LOD Group when the file holds objects named "<part>_LOD0",
//   "<part>_LOD1", ... (export option "All levels in one file").
//
// Other models in the project are left alone: only files with such collider
// pieces, or with the app's part names ("part_0_cylinder_LOD0"), are touched.
//
// .obj files are read by Unity itself, and the model asset is changed while
// it is imported. .glb files need the glTFast package (com.unity.cloud.gltfast
// in the Package Manager); what it imports cannot be changed, so a copy with
// the colliders is saved next to the file as "<name>_physics.prefab". Use
// that prefab in scenes, and keep your own changes in a variant of it,
// because it is written again whenever the .glb changes. When you move or
// delete the .glb, move or delete its prefab too.
//
// The colliders are static. Add a Rigidbody to the model's root to make it
// fall and get pushed around.

using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

namespace ThreeSweep
{
    public class ThreeSweepImport : AssetPostprocessor
    {
        public const string ColliderSuffix = "-convcolonly";
        public const string PrefabSuffix = "_physics.prefab";

        static readonly Regex LodName = new Regex(@"_LOD(\d+)$");
        static readonly Regex OwnLodName = new Regex(@"^part_\d+_\w+_LOD\d+$");

        // Changing this number makes Unity import every model again.
        public override uint GetVersion()
        {
            return 1;
        }

        // Unity's own importer (.obj, .fbx)
        void OnPostprocessModel(GameObject root)
        {
            if (IsExportedModel(root))
                Setup(root);
        }

        // Importers that come from packages (.glb and .gltf with glTFast)
        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            foreach (string path in imported)
            {
                string extension = Path.GetExtension(path).ToLowerInvariant();
                if (extension != ".glb" && extension != ".gltf")
                    continue;
                GameObject model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                if (model == null)
                {
                    if (MentionsColliders(path))
                        Debug.LogWarning("3-Sweep: " + path + " was not imported. Unity needs the glTFast package " +
                                         "(com.unity.cloud.gltfast) for .glb files; .obj exports work without it.");
                    continue;
                }
                if (IsExportedModel(model))
                    SavePhysicsPrefab(model, path);
            }
        }

        /// Adds the colliders and the LOD Group to a model. Safe to call twice.
        public static void Setup(GameObject root)
        {
            AddColliders(root);
            AddLodGroup(root);
        }

        /// True for a model that came out of the 3-Sweep app, before or after Setup.
        public static bool IsExportedModel(GameObject root)
        {
            foreach (MeshFilter filter in root.GetComponentsInChildren<MeshFilter>(true))
                if (filter.name.EndsWith(ColliderSuffix) || OwnLodName.IsMatch(filter.name))
                    return true;
            return false;
        }

        static void AddColliders(GameObject root)
        {
            foreach (MeshFilter filter in root.GetComponentsInChildren<MeshFilter>(true))
            {
                GameObject piece = filter.gameObject;
                if (!piece.name.EndsWith(ColliderSuffix) || filter.sharedMesh == null)
                    continue;
                MeshCollider collider = piece.GetComponent<MeshCollider>();
                if (collider == null)
                    collider = piece.AddComponent<MeshCollider>();
                collider.sharedMesh = filter.sharedMesh;
                collider.convex = true;
                // The piece only has to be felt, not seen. Its Mesh Filter stays,
                // so the mesh is easy to find and look at in the Inspector.
                MeshRenderer renderer = piece.GetComponent<MeshRenderer>();
                if (renderer != null)
                    Object.DestroyImmediate(renderer);
            }
        }

        static void AddLodGroup(GameObject root)
        {
            if (root.GetComponentInChildren<LODGroup>(true) != null)
                return; // already there, e.g. made by Unity's own importer

            var levels = new SortedDictionary<int, List<Renderer>>();
            foreach (MeshRenderer renderer in root.GetComponentsInChildren<MeshRenderer>(true))
            {
                Match match = LodName.Match(renderer.name);
                if (!match.Success)
                    continue;
                int level = int.Parse(match.Groups[1].Value);
                if (!levels.ContainsKey(level))
                    levels[level] = new List<Renderer>();
                levels[level].Add(renderer);
            }
            if (levels.Count < 2)
                return;

            // The full model is drawn while it is taller than 30% of the screen;
            // each next level takes over at a third of that, and the last one
            // stays until 1%. Change the numbers on the LOD Group to taste.
            var lods = new List<LOD>();
            var all = new List<Renderer>();
            float height = 0.3f;
            foreach (List<Renderer> renderers in levels.Values)
            {
                bool last = lods.Count == levels.Count - 1;
                lods.Add(new LOD(last ? 0.01f : height, renderers.ToArray()));
                all.AddRange(renderers);
                height /= 3f;
            }
            LODGroup group = root.AddComponent<LODGroup>();
            group.SetLODs(lods.ToArray());
            // The group's size comes from the meshes themselves, so it does not
            // depend on the model being in a scene yet (it is not, during import).
            Bounds box = LocalBounds(root.transform, all);
            group.localReferencePoint = box.center;
            group.size = Mathf.Max(box.size.x, Mathf.Max(box.size.y, box.size.z));
        }

        // The box around the renderers' meshes, in the space of `root`.
        static Bounds LocalBounds(Transform root, List<Renderer> renderers)
        {
            bool any = false;
            Bounds box = new Bounds();
            foreach (Renderer renderer in renderers)
            {
                MeshFilter filter = renderer.GetComponent<MeshFilter>();
                if (filter == null || filter.sharedMesh == null)
                    continue;
                Matrix4x4 toRoot = root.worldToLocalMatrix * renderer.transform.localToWorldMatrix;
                Bounds mesh = filter.sharedMesh.bounds;
                for (int corner = 0; corner < 8; corner++)
                {
                    Vector3 sign = new Vector3((corner & 1) * 2 - 1, (corner >> 1 & 1) * 2 - 1, (corner >> 2 & 1) * 2 - 1);
                    Vector3 point = toRoot.MultiplyPoint3x4(mesh.center + Vector3.Scale(mesh.extents, sign));
                    if (any)
                        box.Encapsulate(point);
                    else
                        box = new Bounds(point, Vector3.zero);
                    any = true;
                }
            }
            return box;
        }

        static void SavePhysicsPrefab(GameObject model, string modelPath)
        {
            // A plain copy: it still uses the meshes and materials inside the
            // file, but it can be changed, which the imported model cannot.
            GameObject copy = Object.Instantiate(model);
            copy.name = model.name;
            Setup(copy);
            string prefabPath = Path.ChangeExtension(modelPath, null) + PrefabSuffix;
            PrefabUtility.SaveAsPrefabAsset(copy, prefabPath);
            Object.DestroyImmediate(copy);
        }

        static bool MentionsColliders(string path)
        {
            try
            {
                return Encoding.ASCII.GetString(File.ReadAllBytes(path)).Contains(ColliderSuffix);
            }
            catch (IOException)
            {
                return false;
            }
        }
    }
}
