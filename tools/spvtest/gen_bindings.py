import re, sys, os

# Parse spirv-dis text, emit C++ descriptor binding table.

def parse(path):
    lines = open(path).read().splitlines()
    dec_set, dec_bind = {}, {}
    var_ptr, var_class, types, consts = {}, {}, {}, {}
    for ln in lines:
        m = re.match(r'\s*%(\w+)\s*=\s*Op(\w+)\s*(.*)', ln)
        if m:
            tid, op, rest = m.group(1), m.group(2), m.group(3)
            types['%' + tid] = (op, rest.split())
            if op == 'Constant':
                try:
                    consts['%' + tid] = int(rest.split()[-1])
                except ValueError:
                    pass
            continue
        m2 = re.match(r'\s*OpDecorate\s+%(\w+)\s+(\w+)\s*(.*)', ln)
        if m2:
            vid, what, rest = '%' + m2.group(1), m2.group(2), m2.group(3).split()
            if what == 'DescriptorSet':
                dec_set[vid] = int(rest[0])
            elif what == 'Binding':
                dec_bind[vid] = int(rest[0])
    for tid, (op, ops) in types.items():
        if op == 'Variable':
            var_ptr[tid] = ops[0]
            var_class[tid] = ops[1]
    def pointee2(ptr_id):
        t = types.get('%' + ptr_id)
        if not t or t[0] != 'TypePointer':
            return None
        rt = t[1][1]
        return rt if rt.startswith('%') else '%' + rt
    def array_len(tid):
        cur, total = tid, 1
        for _ in range(16):
            t = types.get(cur)
            if not t: return cur, total
            op, ops = t
            if op == 'TypeRuntimeArray':
                e = ops[0]
                return (e if e.startswith('%') else '%' + e), None
            if op == 'TypeArray':
                e, l = ops[0], ops[1]
                n = consts.get(l)
                if n is None:
                    return (e if e.startswith('%') else '%' + e), 'spec'
                total *= n
                cur = e if e.startswith('%') else '%' + e
                continue
            return cur, total
        return cur, total
    def dtype_name(tid):
        t = types.get(tid)
        if not t: return 'UNIFORM_BUFFER'
        op = t[0]
        return {
            'TypeImage': 'STORAGE_IMAGE' if (len(t[1]) > 5 and t[1][5] != '1') else 'SAMPLED_IMAGE',
            'TypeSampler': 'SAMPLER',
            'TypeSampledImage': 'COMBINED_IMAGE_SAMPLER',
            'TypeAccelerationStructureKHR': 'ACCELERATION_STRUCTURE_KHR',
            'TypeStruct': 'STRUCT',
        }.get(op, 'UNIFORM_BUFFER')
    bindings = {}
    for vid, ptrid in var_ptr.items():
        if vid not in dec_set or vid not in dec_bind:
            continue
        cls = var_class[vid]
        if cls not in ('UniformConstant', 'Uniform', 'StorageBuffer',
                       'UniformTexelBuffer', 'StorageTexelBuffer'):
            continue
        poin = pointee2(ptrid[1:] if ptrid.startswith('%') else ptrid)
        if poin is None:
            continue
        elem, cnt = array_len(poin)
        name = dtype_name(elem)
        if name == 'STRUCT':
            name = 'STORAGE_BUFFER' if cls == 'StorageBuffer' else 'UNIFORM_BUFFER'
        elif cls == 'StorageBuffer' and name == 'SAMPLED_IMAGE':
            name = 'STORAGE_IMAGE'
        if cls == 'UniformTexelBuffer': name = 'UNIFORM_TEXEL_BUFFER'
        if cls == 'StorageTexelBuffer': name = 'STORAGE_TEXEL_BUFFER'
        s, b = dec_set[vid], dec_bind[vid]
        if s != 0:
            print(f'// WARNING set {s} binding {b} {name} ignored', file=sys.stderr)
            continue
        if cnt == 'spec': cnt = 1
        if cnt is None: cnt = 4096
        bindings[(s, b)] = (name, cnt)
    return bindings

VKTYPE = {
    'SAMPLER': 'eSampler',
    'COMBINED_IMAGE_SAMPLER': 'eCombinedImageSampler',
    'SAMPLED_IMAGE': 'eSampledImage',
    'STORAGE_IMAGE': 'eStorageImage',
    'UNIFORM_TEXEL_BUFFER': 'eUniformTexelBuffer',
    'STORAGE_TEXEL_BUFFER': 'eStorageTexelBuffer',
    'UNIFORM_BUFFER': 'eUniformBuffer',
    'STORAGE_BUFFER': 'eStorageBuffer',
    'ACCELERATION_STRUCTURE_KHR': 'eAccelerationStructureKHR',
}

for path in sys.argv[1:]:
    b = parse(path)
    base = os.path.basename(path).replace('fail_', '').replace('.spv', '')
    print(f'// {os.path.basename(path)}')
    print(f'static const VkDescriptorSetLayoutBinding {base}_b[] = {{')
    for (s, bi), (name, cnt) in sorted(b.items(), key=lambda x: x[0][1]):
        print(f'    {{0, {bi}, vk::DescriptorType::{VKTYPE.get(name, "eUniformBuffer")}, {cnt}, vk::ShaderStageFlagBits::eAll}}, // {name}')
    print('};')
