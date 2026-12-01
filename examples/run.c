#include "system_inference.h"
#include <stdio.h>
#include <math.h>

int main(int argc,char **argv) {
    if(argc<2||argc>3)return 2;
    si_client *client=NULL;si_model *model=NULL;si_tensor_result *result=NULL;si_error error={0};
    int status=1;
    float values[]={1,2,3,4};
    si_tensor input={.name="x",.dtype=SI_FLOAT32,.rank=2,.shape={1,4},.count=4,.values=values};
    if(si_connect(argv[1],5000,&client,&error)<0)goto done;
    if(si_acquire_ex(client,"affine-demo","auto","interactive",argc==3?argv[2]:"cpu","deny",60000,&model,&error)<0)goto done;
    if(si_run(model,&input,1,5000,&result,&error)<0)goto done;
    if(result->count!=1||result->tensors[0].dtype!=SI_FLOAT32||result->tensors[0].rank!=2||result->tensors[0].shape[0]!=1||result->tensors[0].shape[1]!=3)return 3;
    float *output=result->tensors[0].values;
    if(fabsf(output[0]-11.25f)>1e-5||fabsf(output[1]-.5f)>1e-5||fabsf(output[2]-12.f)>1e-5)return 4;
    puts(result->receipt_json);status=0;
done:
    if(status)fprintf(stderr,"%s: %s\n",error.code,error.message);
    si_tensor_result_free(result);
    if(model){si_release(model,3000,NULL);si_model_free(model);}
    if(client)si_disconnect(client);
    return status;
}
