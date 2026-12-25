"""Give the adapter its public name and its facts. The tensors are copied byte for byte."""
import sys,gguf
src,out=sys.argv[1:]
r=gguf.GGUFReader(src); w=gguf.GGUFWriter(out,'muse-glimmer')
w.add_type('adapter'); w.add_name('Dio 3.5 Unleashed'); w.add_basename('Dio'); w.add_finetune('Unleashed'); w.add_version('3.5'); w.add_size_label('30B')
w.add_author('NorfBay'); w.add_organization('NorfBay AI'); w.add_url('https://norfbay.ai/dio'); w.add_license('apache-2.0')
w.add_description('LoRA adapter (rank 16) for Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf. Load it at scale 1.0. It includes the rank-1 uncensored adapter from AtomicChat.')
w.add_base_model_count(1); w.add_base_model_name(0,'Muse Glimmer 1.5 30B GSQ RCO IQ2_XS'); w.add_base_model_organization(0,'ISTA DASLab'); w.add_base_model_repo_url(0,'https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF')
w.add_string('adapter.type','lora')
for t in r.tensors: w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
a,b=({t.name:(t.tensor_type,t.shape.tolist(),bytes(t.data.tobytes())) for t in gguf.GGUFReader(f).tensors} for f in (src,out)); assert a==b; print(len(b),'tensors, all identical')
