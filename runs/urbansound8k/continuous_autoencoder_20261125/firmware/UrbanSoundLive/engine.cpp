#include "engine.h"
#include "model_data.h"
#include <cmath>
#include <new>
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_interpreter.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_time.h"
namespace { tflite::MicroMutableOpResolver<7> resolver; alignas(tflite::MicroInterpreter) uint8_t storage[sizeof(tflite::MicroInterpreter)]; tflite::MicroInterpreter* interpreter=nullptr; TfLiteTensor* input=nullptr; TfLiteTensor* output=nullptr; }
bool initializeEngine(uint8_t* arena,size_t size){
 if(interpreter||!arena||reinterpret_cast<uintptr_t>(arena)%16)return false; const auto* model=tflite::GetModel(kModel); if(model->version()!=TFLITE_SCHEMA_VERSION)return false;
 if(resolver.AddConv2D()!=kTfLiteOk||resolver.AddMaxPool2D()!=kTfLiteOk||resolver.AddReshape()!=kTfLiteOk||resolver.AddFullyConnected()!=kTfLiteOk||resolver.AddSoftmax()!=kTfLiteOk||resolver.AddTile()!=kTfLiteOk)return false;
 interpreter=new(storage)tflite::MicroInterpreter(model,resolver,arena,size); if(interpreter->AllocateTensors(true)!=kTfLiteOk)return false; input=interpreter->input(0);output=interpreter->output(0);
 if(!input||!output||input->type!=kTfLiteInt8||output->type!=kTfLiteInt8||input->dims->size!=4||input->dims->data[1]!=20||input->dims->data[2]!=199||input->bytes!=kFeatureCount)return false;
 return std::isfinite(input->params.scale)&&input->params.scale>0&&std::isfinite(output->params.scale)&&output->params.scale>0;
}
bool inferFeatures(float* features,InferenceResult& result){
 if(!interpreter||!input||!output||!features)return false; result={}; uint32_t start=tflite::GetCurrentTimeTicks();
 if(kUseCmn){for(size_t c=0;c<20;++c){double sum=0;for(size_t f=0;f<199;++f)sum+=features[c*199+f];const float mean=static_cast<float>(sum/199.0);for(size_t f=0;f<199;++f)features[c*199+f]-=mean;}}
 for(size_t i=0;i<kFeatureCount;++i){if(!std::isfinite(features[i]))return false;size_t c=i/199;float v=(features[i]-kMean[c])/kScale[c];if(!std::isfinite(v))return false;features[i]=v;float q=v/input->params.scale+input->params.zero_point;if(q<-128||q>127)++result.clipped_values;input->data.int8[i]=static_cast<int8_t>(std::fmax(-128.f,std::fmin(127.f,std::nearbyint(q))));}
 result.prepare_us=tflite::GetCurrentTimeTicks()-start;start=tflite::GetCurrentTimeTicks();if(interpreter->Invoke()!=kTfLiteOk)return false;result.inference_us=tflite::GetCurrentTimeTicks()-start;start=tflite::GetCurrentTimeTicks();
 if(TCC_MODEL_AE){double sq=0;for(size_t i=0;i<kFeatureCount;++i){float restored=(static_cast<int>(output->data.int8[i])-output->params.zero_point)*output->params.scale;float d=features[i]-restored;sq+=static_cast<double>(d)*d;}result.score=static_cast<float>(sq/kFeatureCount);result.prediction=result.score>=kThreshold;}
 else{result.score=(static_cast<int>(output->data.int8[1])-output->params.zero_point)*output->params.scale;result.prediction=result.score>=kThreshold?1:0;}
 result.postprocess_us=tflite::GetCurrentTimeTicks()-start;return std::isfinite(result.score);
}
size_t usedArenaBytes(){return interpreter?interpreter->arena_used_bytes():0;}
uint32_t featureCrc32(const uint8_t* bytes,size_t count){uint32_t crc=0xffffffffu;for(size_t i=0;i<count;++i){crc^=bytes[i];for(int j=0;j<8;++j)crc=(crc>>1)^(0xedb88320u&(0u-(crc&1u)));}return ~crc;}
