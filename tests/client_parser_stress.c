#include "../c/system_inference.c"
int main(void){
 unsigned state=0x572149;const char alphabet[]="{}[],:\\\"0123456789.eE-+truefalsnul \t\r\nabcdefghijklmnopqrstuv\x00\xff";
 for(size_t sample=0;sample<100000;sample++){
  state=state*1664525u+1013904223u;size_t n=state%4096;char*s=malloc(n+1);
  for(size_t i=0;i<n;i++){state=state*1664525u+1013904223u;s[i]=alphabet[(state>>9)%(sizeof(alphabet)-1)];}s[n]=0;
  json j={0};json_parse(&j,s,n);json_free(&j);
 }
 const char*cases[]={"{\"a\":1,\"\\u0061\":2}","{\"x\":\"\\ud83d\\ude00\"}","{\"x\":1e999}","{\"x\":18446744073709551616}","{\"a\":[0,1,2,3]}","{\"x\":\"\\\\\\\"\"}","{\"x\":false}"};
 for(size_t i=0;i<sizeof(cases)/sizeof(cases[0]);i++)for(size_t n=0;n<=strlen(cases[i]);n++){char*s=malloc(n+1);memcpy(s,cases[i],n);s[n]=0;json j={0};json_parse(&j,s,n);json_free(&j);}
 const char nul[]={'{','}',0};json j={0};char *raw=malloc(4);memcpy(raw,nul,3);raw[3]=0;
 if(json_parse(&j,raw,3)==0){json_free(&j);return 1;}json_free(&j);
 return 0;
}
