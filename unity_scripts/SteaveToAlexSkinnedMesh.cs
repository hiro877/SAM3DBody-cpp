using UnityEngine;
using System.Collections;

public class SteaveToAlexSkinnedMesh : MonoBehaviour
{
private SkinnedMeshRenderer smr;
    private Mesh mesh;
    private Vector2[] uv;
    private Vector2 transparentUV = new Vector2(1f, 1f);
    private bool isStarted = false;
    public bool isLeftArm =true;

    void Start()
    {
        smr = GetComponent<SkinnedMeshRenderer>();
        mesh = smr.sharedMesh;
        uv = mesh.uv;

        // すべて透明に初期化
        for (int i = 0; i < uv.Length; i++)
        {
            uv[i] = transparentUV;
        }

        mesh.uv = uv;

        if (isLeftArm)
        {
            ApplyUVLeftArm();
        }
        else
        {
            ApplyUVRightArm();
        }
    }



    void Update()
    {
        if (Input.GetKeyDown(KeyCode.H) && !isStarted)
        {
            isStarted = true;
            StartCoroutine(ApplyUVsSequentially());
        }
    }

    private void ApplyUVLeftArm()
    {
        // 左腕のUVを適用するメソッド
        ApplyUV1();
        ApplyUV3();
        ApplyUV5();
        ApplyUV7();
        ApplyUV9();
        mesh.uv = uv;

        ApplyBackUV1();
        ApplyBackUV3();
        ApplyBackUV5();
        ApplyBackUV7();
        ApplyBackUV9();

        ApplyTopUV1();

        ApplyBottomUV1();

        ApplyRightUV1();
        ApplyRightUV3();
        ApplyRightUV5();
        ApplyRightUV7();
        ApplyRightUV9();

        ApplyLeftUV1();
        ApplyLeftUV3();
        ApplyLeftUV5();
        ApplyLeftUV7();
        ApplyLeftUV9();
    }

    private void ApplyUVRightArm(){
        // 右腕のUVを適用するメソッド
        ApplyFrontUV_RightArm();
        ApplyBackUV_RightArm();
        ApplyTopUV_RightArm();
        ApplyBottomUV_RightArm();
        ApplyLeftUV_RightArm();
        ApplyRight_RightArm();

    }


    IEnumerator ApplyUVsSequentially()
    {
        ApplyUV1();
        mesh.uv = uv;
        yield return new WaitForSeconds(1f);
        ApplyUV3();
        mesh.uv = uv;
        yield return new WaitForSeconds(1f);
        ApplyUV5();
        mesh.uv = uv;
        yield return new WaitForSeconds(1f);
        ApplyUV7();
        mesh.uv = uv;
        yield return new WaitForSeconds(1f);
        ApplyUV9();
        mesh.uv = uv;
        Debug.Log("UV更新が完了しました");
    }

    void ApplyUV1()
    {
        // Vector2 uvLT = new Vector2(0.6875f, 0.375f);
        // Vector2 uvRT = new Vector2(0.734375f, 0.375f);
        // Vector2 uvLB = new Vector2(0.6875f, 0.2521f);
        // Vector2 uvRB = new Vector2(0.734375f, 0.2521f);
        
        Vector2 uvLT = new Vector2(0.734375f, 0.375f);
        Vector2 uvRT = new Vector2(0.6875f, 0.375f);
        Vector2 uvLB = new Vector2(0.734375f, 0.2521f);
        Vector2 uvRB = new Vector2(0.6875f, 0.2521f);
        int[] idx = { 0, 2, 3, 1 };
        uv[idx[0]] = uvLT;
        uv[idx[1]] = uvRT;
        uv[idx[2]] = uvLB;
        uv[idx[3]] = uvRB;
    }

    void ApplyUV3()
    {
        // Vector2 uvLT = new Vector2(0.6875f, 0.2521f);
        // Vector2 uvRT = new Vector2(0.734375f, 0.2521f);
        // Vector2 uvLB = new Vector2(0.6875f, 0.1906f);
        // Vector2 uvRB = new Vector2(0.734375f, 0.1906f);

        Vector2 uvLT = new Vector2(0.734375f, 0.2521f);
        Vector2 uvRT = new Vector2(0.6875f, 0.2521f);
        Vector2 uvLB = new Vector2(0.734375f, 0.1906f);
        Vector2 uvRB = new Vector2(0.6875f, 0.1906f);
        uv[3] = uvLT;
        uv[1] = uvRT;
        uv[5] = uvLB;
        uv[4] = uvRB;
    }

    void ApplyUV5()
    {
        // Vector2 uvLT = new Vector2(0.6875f, 0.1906f);
        // Vector2 uvRT = new Vector2(0.734375f, 0.1906f);
        // Vector2 uvLB = new Vector2(0.6875f, 0.0920f);
        // Vector2 uvRB = new Vector2(0.734375f, 0.0920f);

        Vector2 uvLT = new Vector2(0.734375f, 0.1906f);
        Vector2 uvRT = new Vector2(0.6875f, 0.1906f);
        Vector2 uvLB = new Vector2(0.734375f, 0.0920f);
        Vector2 uvRB = new Vector2(0.6875f, 0.0920f);
        uv[5] = uvLT;
        uv[4] = uvRT;
        uv[7] = uvLB;
        uv[6] = uvRB;
    }

    void ApplyUV7()
    {
    //     Vector2 uvLT = new Vector2(0.6875f, 0.0920f);
    //     Vector2 uvRT = new Vector2(0.734375f, 0.0920f);
    //     Vector2 uvLB = new Vector2(0.6875f, 0.0614f);
    //     Vector2 uvRB = new Vector2(0.734375f, 0.0614f);

        Vector2 uvLT = new Vector2(0.734375f, 0.0920f);
        Vector2 uvRT = new Vector2(0.6875f, 0.0920f);
        Vector2 uvLB = new Vector2(0.734375f, 0.0614f);
        Vector2 uvRB = new Vector2(0.6875f, 0.0614f);
        uv[7] = uvLT;
        uv[6] = uvRT;
        uv[8] = uvLB;
        uv[9] = uvRB;
    }

    void ApplyUV9()
    {
        // Vector2 uvLT = new Vector2(0.6875f, 0.0614f);
        // Vector2 uvRT = new Vector2(0.734375f, 0.0614f);
        // Vector2 uvLB = new Vector2(0.6875f, 0f);
        // Vector2 uvRB = new Vector2(0.734375f, 0f);

        Vector2 uvLT = new Vector2(0.734375f, 0.0614f);
        Vector2 uvRT = new Vector2(0.6875f, 0.0614f);
        Vector2 uvLB = new Vector2(0.734375f, 0f);
        Vector2 uvRB = new Vector2(0.6875f, 0f);
        uv[8] = uvLT;
        uv[9] = uvRT;
        uv[11] = uvLB;
        uv[10] = uvRB;
    }

    private void ApplyBackUV1(){
        uv[12] = new Vector2(0.84375f, 0.375f);
        uv[13] = new Vector2(0.796875f, 0.2521f);
        uv[14] = new Vector2(0.796875f, 0.375f);
        uv[15] = new Vector2(0.84375f, 0.2521f);
        mesh.uv = uv;
    }

    private void ApplyBackUV3(){
        uv[16] = new Vector2(0.796875f, 0.1906f);
        uv[17] = new Vector2(0.84375f, 0.1906f);
        mesh.uv = uv;
    }

    private void ApplyBackUV5(){
        uv[18] = new Vector2(0.796875f, 0.0920f);
        uv[19] = new Vector2(0.84375f, 0.0920f);
        mesh.uv = uv;
    }

    private void ApplyBackUV7(){
        uv[20] = new Vector2(0.84375f, 0.0614f);
        uv[21] = new Vector2(0.796875f, 0.0614f);;
        mesh.uv = uv;
    }
    private void ApplyBackUV9(){
        uv[22] = new Vector2(0.796875f, 0f);
        uv[23] = new Vector2(0.84375f, 0f);
        mesh.uv = uv;
    }

    private void ApplyTopUV1(){
        uv[24] = new Vector2(0.734375f, 0.5f);
        uv[25] = new Vector2(0.734375f, 0.375f);
        uv[26] = new Vector2(0.6875f, 0.375f);
        uv[27] = new Vector2(0.6875f, 0.5f);
        mesh.uv = uv;
    }

    private void ApplyBottomUV1(){
        uv[28] = new Vector2(0.734375f, 0.5f);
        uv[29] = new Vector2(0.734375f, 0.375f);
        uv[30] = new Vector2(0.78125f, 0.375f);
        uv[31] = new Vector2(0.78125f, 0.5f);
        mesh.uv = uv;
    }

    private void ApplyRightUV1(){
        uv[32] = new Vector2(0.625f, 0.375f);
        uv[33] = new Vector2(0.6875f, 0.375f);
        uv[34] = new Vector2(0.6875f, 0.2521f);
        uv[35] = new Vector2(0.625f, 0.2521f);
        mesh.uv = uv;
    }

    private void ApplyRightUV3(){
        uv[36] = new Vector2(0.6875f, 0.1906f);
        uv[37] = new Vector2(0.625f, 0.1906f);
        mesh.uv = uv;
    }

    private void ApplyRightUV5(){
        uv[38] = new Vector2(0.6875f, 0.0920f);
        uv[39] = new Vector2(0.625f, 0.0920f);
        mesh.uv = uv;
    }

    private void ApplyRightUV7(){
        uv[40] = new Vector2(0.6875f, 0.0614f);
        uv[41] = new Vector2(0.625f, 0.0614f);
        mesh.uv = uv;
    }

    private void ApplyRightUV9(){
        uv[42] = new Vector2(0.6875f, 0f);
        uv[43] = new Vector2(0.625f, 0f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV1(){
        uv[44] = new Vector2(0.796875f, 0.2521f);
        uv[45] = new Vector2(0.734375f, 0.375f);
        uv[46] = new Vector2(0.796875f, 0.375f);
        uv[47] = new Vector2(0.734375f, 0.2521f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV3(){
        uv[48] = new Vector2(0.796875f, 0.1906f);
        uv[49] = new Vector2(0.734375f, 0.1906f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV5(){
        uv[50] = new Vector2(0.796875f, 0.0920f);
        uv[51] = new Vector2(0.734375f, 0.0920f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV7(){
        uv[52] = new Vector2(0.734375f, 0.0614f);
        uv[53] = new Vector2(0.796875f, 0.0614f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV9(){
        uv[54] = new Vector2(0.796875f, 0f);
        uv[55] = new Vector2(0.734375f, 0f);
        mesh.uv = uv;
    }

    //////////////////////////////////////
    /// 右腕のUVを適用するメソッド
    //////////////////////////////////////
    private void ApplyFrontUV_RightArm(){
        uv[0] = new Vector2(0.6875f, 0.2521f);
        uv[1] = new Vector2(0.6875f, 0.375f);
        uv[2] = new Vector2(0.734375f, 0.375f);
        uv[3] = new Vector2(0.734375f, 0.2521f);

        uv[4] = new Vector2(0.6875f, 0.1906f);
        uv[5] = new Vector2(0.734375f, 0.1906f);

        uv[6] = new Vector2(0.6875f, 0.0920f);
        uv[7] = new Vector2(0.734375f, 0.0920f);

        uv[8] = new Vector2(0.734375f, 0.0614f);
        uv[9] = new Vector2(0.6875f, 0.0614f);

        uv[10] = new Vector2(0.6875f, 0f);
        uv[11] = new Vector2(0.734375f, 0f);
        mesh.uv = uv;
    }

    private void ApplyBackUV_RightArm(){
        uv[12] = new Vector2(0.78125f, 0.2521f);
        uv[13] = new Vector2(0.78125f, 0.375f);
        uv[14] = new Vector2(0.84375f, 0.375f);
        uv[15] = new Vector2(0.84375f, 0.2521f);

        uv[16] = new Vector2(0.78125f, 0.1906f);
        uv[17] = new Vector2(0.84375f, 0.1906f);

        uv[18] = new Vector2(0.78125f, 0.0920f);
        uv[19] = new Vector2(0.84375f, 0.0920f);

        uv[20] = new Vector2(0.84375f, 0.0614f);
        uv[21] = new Vector2(0.78125f, 0.0614f);

        uv[22] = new Vector2(0.78125f, 0f);
        uv[23] = new Vector2(0.84375f, 0f);
        mesh.uv = uv;
    }

    private void ApplyTopUV_RightArm(){
        uv[24] = new Vector2(0.6875f, 0.375f);
        uv[25] = new Vector2(0.6875f, 0.5f);
        uv[26] = new Vector2(0.734375f, 0.5f);
        uv[27] = new Vector2(0.734375f, 0.375f);
        mesh.uv = uv;
    }

    private void ApplyBottomUV_RightArm(){
        uv[28] = new Vector2(0.78125f, 0.375f);
        uv[29] = new Vector2(0.78125f, 0.5f);
        uv[30] = new Vector2(0.734375f, 0.5f);
        uv[31] = new Vector2(0.734375f, 0.375f);
        mesh.uv = uv;
    }

    private void ApplyLeftUV_RightArm(){
        uv[32] = new Vector2(0.734375f, 0.375f);
        uv[33] = new Vector2(0.796875f, 0.375f);
        uv[34] = new Vector2(0.796875f, 0.2521f);
        uv[35] = new Vector2(0.734375f, 0.2521f);

        uv[36] = new Vector2(0.796875f, 0.1906f);
        uv[37] = new Vector2(0.734375f, 0.1906f);

        uv[38] = new Vector2(0.796875f, 0.0920f);
        uv[39] = new Vector2(0.734375f, 0.0920f);

        uv[40] = new Vector2(0.796875f, 0.0614f);
        uv[41] = new Vector2(0.734375f, 0.0614f);

        uv[42] = new Vector2(0.796875f, 0f);
        uv[43] = new Vector2(0.734375f, 0f);
        mesh.uv = uv;
    }

    private void ApplyRight_RightArm(){
        uv[44] = new Vector2(0.6875f, 0.2521f);
        uv[45] = new Vector2(0.625f, 0.375f);
        uv[46] = new Vector2(0.6875f, 0.375f);
        uv[47] = new Vector2(0.625f, 0.2521f);

        uv[48] = new Vector2(0.6875f, 0.1906f);
        uv[49] = new Vector2(0.625f, 0.1906f);

        uv[50] = new Vector2(0.6875f, 0.0920f);
        uv[51] = new Vector2(0.625f, 0.0920f);

        uv[52] = new Vector2(0.6875f, 0.0614f);
        uv[53] = new Vector2(0.625f, 0.0614f);

        uv[54] = new Vector2(0.6875f, 0f);
        uv[55] = new Vector2(0.625f, 0f);
        mesh.uv = uv;
    }
}
