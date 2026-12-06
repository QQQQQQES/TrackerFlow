using System;
using System.IO;
using System.Collections;
using System.Globalization;
using System.Reflection;
using UnityEngine;

// Sync RGB-D acquisition for an isolated forest player. The student gets images only.
public class AuthorAutoCollect : MonoBehaviour {
    private MonoBehaviour collector;
    private const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    public static void Install(MonoBehaviour source) {
        if (String.IsNullOrEmpty(Environment.GetEnvironmentVariable("OFFLINE_RENDER_ROOT"))) return;
        source.gameObject.AddComponent<AuthorAutoCollect>().collector = source;
    }
    private object Field(object owner, string name) {
        return owner.GetType().GetField(name,Flags).GetValue(owner);
    }
    private object Call(string name, params object[] args) {
        return collector.GetType().GetMethod(name,Flags).Invoke(collector,args);
    }
    private Camera Sensor(object drone, string name) {
        object sensor=Field(drone,name);
        return (Camera)sensor.GetType().GetProperty("m_camera",Flags).GetValue(sensor,null);
    }
    private static float Number(string s) { return float.Parse(s, CultureInfo.InvariantCulture); }

    // This board is a child of the character: local -Z is the character's back.
    private GameObject plate;
    private Renderer[] actorRenderers;
    private bool[] originalRendererEnabled;
    private Texture2D normalArtwork;
    private Texture2D negativeControlArtwork;
    private Material plateMaterial;
    private bool negativeArtworkActive;
    private static string F3(Vector3 value) {
        return String.Format(CultureInfo.InvariantCulture,"{0:R},{1:R},{2:R}",value.z,-value.x,value.y);
    }
    private static Vector3 RosPoint(string[] fields,int index) {
        return new Vector3(-Number(fields[index+1]),Number(fields[index+2]),Number(fields[index]));
    }
    private Transform ActorTransform(object target) {
        if(target is Component)return ((Component)target).transform;
        foreach(FieldInfo info in target.GetType().GetFields(Flags)) {
            object value=info.GetValue(target);
            if(value is GameObject)return ((GameObject)value).transform;
            if(value is Transform)return (Transform)value;
        }
        throw new Exception("Character transform unavailable");
    }
    // Front-facing circular mesh with UVs spanning the disc. Depth/shadows are circular too.
    private static Mesh DiscMesh() {
        const int segments=64;
        var mesh=new Mesh(); mesh.name="Cooperative circular badge geometry";
        var vertices=new Vector3[segments+1];
        var uv=new Vector2[segments+1];
        var normals=new Vector3[segments+1];
        var indices=new int[3*segments];
        vertices[0]=Vector3.zero; uv[0]=new Vector2(.5f,.5f); normals[0]=Vector3.back;
        for(int i=0;i<segments;i++) {
            float angle=6.28318530718f*i/segments;
            float x=.5f*Mathf.Cos(angle), y=.5f*Mathf.Sin(angle);
            vertices[i+1]=new Vector3(x,y,0f); uv[i+1]=new Vector2(x+.5f,y+.5f); normals[i+1]=Vector3.back;
            indices[i*3]=0; indices[i*3+1]=1+(i+1)%segments; indices[i*3+2]=i+1;
        }
        mesh.vertices=vertices; mesh.uv=uv; mesh.normals=normals; mesh.triangles=indices;
        return mesh;
    }
    private void SetupBoard(Transform actor,string root) {
        actorRenderers=actor.GetComponentsInChildren<Renderer>(true);
        originalRendererEnabled=new bool[actorRenderers.Length];
        for(int i=0;i<actorRenderers.Length;i++)originalRendererEnabled[i]=actorRenderers[i]!=null && actorRenderers[i].enabled;
        plate=GameObject.CreatePrimitive(PrimitiveType.Quad);
        bool circle=Environment.GetEnvironmentVariable("OFFLINE_BADGE_SHAPE")=="GPC_CIRCLE";
        if(circle)plate.GetComponent<MeshFilter>().sharedMesh=DiscMesh();
        plate.name=circle?"Cooperative volunteer GPC circular badge":"Offline cooperative participant ID17";
        plate.transform.SetParent(actor,false);
        plate.transform.localPosition=new Vector3(0,1.16f,-.32f);
        plate.transform.localRotation=Quaternion.identity;
        float diameter=circle?.46f:.56f;
        plate.transform.localScale=new Vector3(diameter,diameter,1f);
        Collider col=plate.GetComponent<Collider>();if(col!=null)col.enabled=false;
        Texture2D tex=new Texture2D(256,256);
        string artwork=circle?"/green_purple_cyan.png":"/tag17.png";
        if(!ImageConversion.LoadImage(tex,File.ReadAllBytes(root+artwork)))throw new Exception("Cannot load wearable artwork");
        tex.filterMode=FilterMode.Point;
        normalArtwork=tex;
        if(circle && File.Exists(root+"/wrong_circle.png")) {
            negativeControlArtwork=new Texture2D(256,256);
            if(!ImageConversion.LoadImage(negativeControlArtwork,File.ReadAllBytes(root+"/wrong_circle.png")))
                throw new Exception("Invalid QA negative-control texture");
            negativeControlArtwork.filterMode=FilterMode.Point;
        }
        Shader shader=Shader.Find("Unlit/Texture");
        var paths=new System.Collections.Generic.List<string>();
        foreach(Shader loaded in Resources.FindObjectsOfTypeAll<Shader>())paths.Add(loaded.name);
        File.WriteAllText(root+"/shaders.txt",String.Join("\n",paths.ToArray()));
        if(shader==null) shader=Shader.Find("Universal Render Pipeline/Unlit");
        if(shader==null) shader=Shader.Find("Universal Render Pipeline/Lit");
        if(shader==null) shader=Shader.Find("Standard");
        Material material=shader==null?new Material(actorRenderers[0].sharedMaterial):new Material(shader);
        plateMaterial=material;
        material.mainTexture=tex;
        if(material.HasProperty("_BaseMap"))material.SetTexture("_BaseMap",tex);
        if(material.HasProperty("_MainTex"))material.SetTexture("_MainTex",tex);
        if(material.HasProperty("_BaseColor"))material.SetColor("_BaseColor",Color.white);
        if(material.HasProperty("_Color"))material.SetColor("_Color",Color.white);
        File.WriteAllText(root+"/board_shader.txt",material.shader.name);
        plate.GetComponent<Renderer>().material=material;
    }
    private void PlaceActor(object target, string[] fields, Transform actor, string mode) {
        Vector3 position=RosPoint(fields,5);
        bool found=false;float actorBase=position.y;float actorFloor=float.NegativeInfinity;
        foreach(var hit in Physics.RaycastAll(position+Vector3.up*50f,Vector3.down,100f,~0,QueryTriggerInteraction.Ignore)){
            if(hit.collider is TerrainCollider && hit.point.y<=actorBase+.5f && hit.point.y>actorFloor){actorFloor=hit.point.y;found=true;}
        }
        if(!found)throw new Exception("No terrain hit on ground ray");
        position.y=actorFloor;
        float yaw=Number(fields[8]);
        Quaternion heading=Quaternion.LookRotation(new Vector3(-Mathf.Sin(yaw),0,Mathf.Cos(yaw)),Vector3.up);
        Animator animator=(Animator)Field(collector,"_targetAnimator");
        if(animator!=null) {
            System.Type type=collector.GetType();BindingFlags stat=BindingFlags.Static|BindingFlags.Public|BindingFlags.NonPublic;
            animator.SetBool((int)type.GetField("OnGroundParam",stat).GetValue(null),true);
            animator.SetBool((int)type.GetField("CrouchParam",stat).GetValue(null),false);
            animator.SetFloat((int)type.GetField("ForwardParam",stat).GetValue(null),Mathf.Clamp01(Number(fields[10])/4f));
            animator.SetFloat((int)type.GetField("TurnParam",stat).GetValue(null),0f);
            animator.Play((int)type.GetField("GroundedState",stat).GetValue(null),0,Number(fields[9]));
            animator.Update(0f);
        }
        actor.SetPositionAndRotation(position,heading);
        for(int i=0;i<actorRenderers.Length;i++){
            if(actorRenderers[i]!=null) actorRenderers[i].enabled = mode!="empty" && originalRendererEnabled[i];
        }
        bool negative=mode=="wrong";
        if(negative!=negativeArtworkActive) {
            if(negative && negativeControlArtwork==null)throw new Exception("No negative-control artwork");
            Texture2D texture=negative?negativeControlArtwork:normalArtwork;
            plateMaterial.mainTexture=texture;
            if(plateMaterial.HasProperty("_BaseMap"))plateMaterial.SetTexture("_BaseMap",texture);
            if(plateMaterial.HasProperty("_MainTex"))plateMaterial.SetTexture("_MainTex",texture);
            negativeArtworkActive=negative;
        }
        plate.GetComponent<Renderer>().enabled=mode=="tag" || negative;
    }
    private static RenderTexture DoubleTarget(RenderTexture original) {
        var descriptor=original.descriptor;
        descriptor.width=original.width*2;
        descriptor.height=original.height*2;
        var result=new RenderTexture(descriptor);
        if(!result.Create())throw new Exception("Cannot allocate native 2x camera target");
        return result;
    }
    private IEnumerator Start() {
        string root=Environment.GetEnvironmentVariable("OFFLINE_RENDER_ROOT");
        yield return new WaitForSecondsRealtime(3);
        Call("ResolveManagers");
        yield return (IEnumerator)Call("EnsureActors");
        object drone=Field(collector,"_drone");
        Camera rgb=Sensor(drone,"rgbCameraSensor"), depth=Sensor(drone,"depthCameraSensor");
        bool highResolution=Environment.GetEnvironmentVariable("OFFLINE_FOREST_SENSOR_SCALE")=="2";
        RenderTexture baseRgb=rgb.targetTexture, baseDepth=depth.targetTexture;
        RenderTexture hiRgb=null,hiDepth=null;
        try {
            if(highResolution){
                hiRgb=DoubleTarget(baseRgb);hiDepth=DoubleTarget(baseDepth);
                rgb.targetTexture=hiRgb;depth.targetTexture=hiDepth;
            }
            Call("PrepareTextures");
        } finally {
            if(highResolution){rgb.targetTexture=baseRgb;depth.targetTexture=baseDepth;}
        }
        bool wearable=Environment.GetEnvironmentVariable("OFFLINE_WEARABLE_TAG")=="17";
        object targetHandle=Field(collector,"_target");
        Transform actorRoot=null;
        if(wearable) {
            try {actorRoot=ActorTransform(targetHandle);SetupBoard(actorRoot,root);}
            catch(Exception error){File.WriteAllText(root+"/error.txt",error.ToString());yield break;}
        } else foreach(Renderer r in (Renderer[])Field(collector,"_targetRenderers")) if(r!=null) r.enabled=false;
        // Move actor out of the survey area and suppress body/camera self geometry.
        Component target=Field(collector,"_target") as Component;
        if(!wearable && target!=null) {
            foreach(Renderer r in target.GetComponentsInChildren<Renderer>(true))r.enabled=false;
            foreach(Collider c in target.GetComponentsInChildren<Collider>(true))c.enabled=false;
        }
        Component vehicle=drone as Component;
        if(vehicle!=null) {
            foreach(Renderer r in vehicle.GetComponentsInChildren<Renderer>(true))r.enabled=false;
            foreach(Collider c in vehicle.GetComponentsInChildren<Collider>(true))c.enabled=false;
        }
        var trunk=GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        trunk.name="TrackFlow controlled tree trunk";
        trunk.transform.position=new Vector3(56.55f,2.0f,13.55f);
        trunk.transform.localScale=new Vector3(.52f,2.0f,.52f);
        var trunkMaterial=new Material(plateMaterial.shader);
        var bark=new Color(.32f,.21f,.12f);
        if(trunkMaterial.HasProperty("_BaseColor")) trunkMaterial.SetColor("_BaseColor",bark);
        if(trunkMaterial.HasProperty("_Color")) trunkMaterial.SetColor("_Color",bark);
        trunk.GetComponent<Renderer>().material=trunkMaterial;
        // Unity's visual cylinder has no exact cylinder collider. Use a box
        // enclosing the .52 m diameter cylinder in the clearance test.
        DestroyImmediate(trunk.GetComponent<Collider>());
        trunk.AddComponent<BoxCollider>().size=new Vector3(1f,2f,1f);
        File.WriteAllText(root+"/ready",rgb.fieldOfView.ToString(CultureInfo.InvariantCulture)+","+rgb.aspect.ToString(CultureInfo.InvariantCulture)+","+depth.fieldOfView.ToString(CultureInfo.InvariantCulture)+","+depth.aspect.ToString(CultureInfo.InvariantCulture));
        var batchObstacle=new GameObject("Pilot variable obstacle");
        var block=GameObject.CreatePrimitive(PrimitiveType.Cube);
        block.transform.SetParent(batchObstacle.transform,false);
        block.GetComponent<Renderer>().material=trunkMaterial;
        batchObstacle.SetActive(false);
        while(!File.Exists(root+"/stop")) {
            if (File.Exists(root+"/obstacle.csv")) {
                var f=File.ReadAllText(root+"/obstacle.csv").Trim().Split(',');
                batchObstacle.SetActive(f.Length==6);
                if(f.Length==6){
                    batchObstacle.transform.position=RosPoint(f,0);
                    block.transform.localScale=new Vector3(Number(f[4]),Number(f[5]),Number(f[3]));
                }
                Physics.SyncTransforms();
                File.Delete(root+"/obstacle.csv");
                File.WriteAllText(root+"/obstacle.done","ok");
            }
            if (File.Exists(root+"/sight.csv")) {
                var result=new System.Text.StringBuilder();
                Physics.SyncTransforms();
                foreach(string line in File.ReadAllText(root+"/sight.csv").Trim().Split((char)10)){
                    var f=line.Split(',');
                    Vector3 start=RosPoint(f,1), end=RosPoint(f,4), delta=end-start;
                    bool blocked=false;
                    if(delta.magnitude>.3f){
                        var direction=delta.normalized;
                        var side=Vector3.Cross(direction,Vector3.up).normalized*.10f;
                        var vertical=Vector3.Cross(side.normalized,direction)*.10f;
                        blocked=true;
                        foreach(var offset in new[]{Vector3.zero,side,-side,vertical,-vertical}){
                            bool rayBlocked=false;
                            foreach(var hit in Physics.RaycastAll(start+offset+.12f*direction,direction,delta.magnitude-.24f,~0,QueryTriggerInteraction.Ignore)){
                                if(!hit.collider.transform.IsChildOf(actorRoot)){rayBlocked=true;break;}
                            }
                            if(!rayBlocked){blocked=false;break;}
                        }
                    }
                    result.AppendLine(f[0]+","+(blocked?"0":"0.1"));
                }
                File.Delete(root+"/sight.csv");
                File.WriteAllText(root+"/sight.tmp",result.ToString());
                File.WriteAllText(root+"/donesight","ok");
            }
            if (File.Exists(root+"/geometry.csv")) {
                var result=new System.Text.StringBuilder();Physics.SyncTransforms();
                foreach (string line in File.ReadAllText(root+"/geometry.csv").Trim().Split((char)10)){
                    var f=line.Split(',');var p=RosPoint(f,1);bool valid=false;float anchorY=p.y;float floorY=float.NegativeInfinity;
                    foreach(var h in Physics.RaycastAll(p+Vector3.up*50f,Vector3.down,100f,~0,QueryTriggerInteraction.Ignore)){
                        if(h.collider is TerrainCollider && h.point.y<=anchorY+.15f && h.point.y>floorY){floorY=h.point.y;valid=true;}
                    }
                    if(valid)p.y=floorY+1.5f;
                    if(f.Length==5)p.y=Number(f[4]);
                    bool body=false,margin=false;
                    {var hits=new Collider[256];int num=Physics.OverlapSphereNonAlloc(p,.45f,hits,~0,QueryTriggerInteraction.Ignore);for(int k=0;k<num;k++)if(!hits[k].transform.IsChildOf(actorRoot))margin=true;}
                    if(margin){var hits=new Collider[256];int num=Physics.OverlapSphereNonAlloc(p,.25f,hits,~0,QueryTriggerInteraction.Ignore);for(int k=0;k<num;k++)if(!hits[k].transform.IsChildOf(actorRoot))body=true;}
                    float lo=0f, hi=4f;
                    var buf=new Collider[256];
                    for (int pass=0;pass<15;pass++){
                        float mid=(lo+hi)*.5f;
                        int n=Physics.OverlapSphereNonAlloc(p,mid,buf,~0,QueryTriggerInteraction.Ignore);
                        if(n==buf.Length)throw new Exception("clearance buffer saturated");
                        bool touch=false;
                        for(int j=0;j<n;j++)if(!buf[j].transform.IsChildOf(actorRoot)){touch=true;break;}
                        if(touch)hi=mid;else lo=mid;
                    }
                    result.AppendLine(f[0]+","+p.y.ToString("R",CultureInfo.InvariantCulture)+","+(valid?1:0)+","+(body?1:0)+","+(margin?1:0)+","+lo.ToString("R",CultureInfo.InvariantCulture)+","+hi.ToString("R",CultureInfo.InvariantCulture));
                }
                File.Delete(root+"/geometry.csv");
                File.WriteAllText(root+"/geo.tmp",result.ToString());File.WriteAllText(root+"/donegeo","ok");
            }
            string request=root+"/request";
            if(!File.Exists(request)) {yield return null;continue;}
            try {
                string[] f=File.ReadAllText(request).Trim().Split(',');
                File.Delete(request);
                int seq=int.Parse(f[0]);
                if(wearable && f.Length!=11 && f.Length!=12 && f.Length!=15 && f.Length!=16)throw new Exception("Wearable mode needs camera and actor poses, motion phase and speed");
                if(!wearable && f.Length!=5)throw new Exception("Camera mode expects five fields");
                if(wearable) {
                    string mode=f.Length==16?f[15]:(f.Length==12?f[11]:"tag");
                    if(mode!="tag" && mode!="bare" && mode!="empty" && mode!="wrong")throw new Exception("Unknown sample variant");
                    PlaceActor(targetHandle,f,actorRoot,mode);
                }
                Vector3 position=new Vector3(-Number(f[2]),Number(f[3]),Number(f[1]));
                float yaw=Number(f[4]);
                Quaternion rotation=Quaternion.LookRotation(new Vector3(-Mathf.Sin(yaw),0,Mathf.Cos(yaw)),Vector3.up);
                if(f.Length>=15) rotation=new Quaternion(Number(f[11]),Number(f[12]),Number(f[13]),Number(f[14]));
                rgb.transform.SetPositionAndRotation(position,rotation);
                depth.transform.SetPositionAndRotation(position,rotation);
                int before=Time.frameCount;
                try {
                    if(highResolution){rgb.targetTexture=hiRgb;depth.targetTexture=hiDepth;}
                    Call("RenderInto",rgb,Field(collector,"_rgbTexture"));
                    Call("RenderInto",depth,Field(collector,"_depthFloatTexture"));
                } finally {
                    if(highResolution){rgb.targetTexture=baseRgb;depth.targetTexture=baseDepth;}
                }
                File.WriteAllBytes(root+"/rgb.jpg",ImageConversion.EncodeToJPG((Texture2D)Field(collector,"_rgbTexture"),95));
                File.WriteAllBytes(root+"/depth.png",(byte[])Call("EncodeDepthMillimetrePng"));
                if(wearable) {
                    string meta=String.Format(CultureInfo.InvariantCulture,"{0},{1},{2},{3},{4},{5},{6},{7}",
                            seq,before,Time.frameCount,F3(rgb.transform.position),F3(depth.transform.position),F3(actorRoot.position),
                            F3(plate.transform.position),F3(plate.transform.lossyScale));
                    File.WriteAllText(root+"/frame_meta.csv",meta+","+F3(rgb.transform.forward)+","+F3(rgb.transform.up)+","+F3(depth.transform.forward)+","+F3(depth.transform.up));
                }
                File.WriteAllText(root+"/response",seq.ToString());

            } catch(Exception ex) { File.WriteAllText(root+"/error.txt",ex.ToString());yield break; }
            yield return null;
        }
        yield break;
    }
}
