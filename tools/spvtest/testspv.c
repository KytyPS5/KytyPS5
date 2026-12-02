// Minimal Vulkan pipeline-creation repro for KytyPS5-GTA failing shaders (C API).
// Usage: testspv <mode> [spvdir]
//   pairA pairB all vsA vsB psA psB
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t set, bind; VkDescriptorType type; uint32_t count; } Bind;

static uint32_t* load_spv(const char* path, size_t* words) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    uint32_t* out = malloc(n * 4);
    if (fread(out, 4, n, f) != (size_t)n) { fprintf(stderr, "read fail\n"); exit(2); }
    fclose(f); *words = n; return out;
}

static VkDescriptorSetLayout make_dsl(VkDevice dev, const Bind* bs, uint32_t n) {
    VkDescriptorSetLayoutBinding* v = calloc(n, sizeof(*v));
    for (uint32_t i = 0; i < n; i++) {
        v[i].binding = bs[i].bind;
        v[i].descriptorType = bs[i].type;
        v[i].descriptorCount = bs[i].count;
        v[i].stageFlags = VK_SHADER_STAGE_ALL;
    }
    VkDescriptorSetLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = n; ci.pBindings = v;
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorSetLayout(dev, &ci, NULL, &l);
    if (r != VK_SUCCESS) { fprintf(stderr, "dsl failed %d\n", r); exit(3); }
    free(v); return l;
}

static VkShaderModule mkmod(VkDevice dev, const char* path) {
    size_t n; uint32_t* code = load_spv(path, &n);
    VkShaderModuleCreateInfo mci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mci.codeSize = n * 4; mci.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &mci, NULL, &m);
    printf("module %-40s -> %d\n", path, (int)r);
    free(code); return m;
}

static VkPipelineCache g_pc;
static VkPipelineCache g_pc;
static void test_pipe(const char* name, VkDevice dev, const char* vs_path, const char* ps_path,
                      const Bind* bs, uint32_t nbind) {
    VkShaderModule vs = vs_path ? mkmod(dev, vs_path) : VK_NULL_HANDLE;
    VkShaderModule ps = ps_path ? mkmod(dev, ps_path) : VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = make_dsl(dev, bs, nbind);
    VkPushConstantRange pcr = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 128};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1; pci.pSetLayouts = &dsl;
    pci.pushConstantRangeCount = 1; pci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &pci, NULL, &pl);
    printf("%-14s stages...
", name);

    VkPipelineShaderStageCreateInfo stages[2] = {};
    uint32_t n = 0;
    if (vs) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[n].module = vs; stages[n].pName = "main"; n++; }
    if (ps) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[n].module = ps; stages[n].pName = "main"; n++; }
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vw = {0, 0, 1, 1, 0, 1};
    VkRect2D sc = {{0, 0}, {1, 1}};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vw, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba = {};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba};
    VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1, .pColorAttachmentFormats = &cf,
        .depthAttachmentFormat = VK_FORMAT_UNDEFINED,
        .stencilAttachmentFormat = VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &ri, .stageCount = n, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pColorBlendState = &cb, .layout = pl};
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(dev, g_pc, 1, &pi, NULL, &pipe);
    printf("%-14s -> %d\n", name, (int)r);
    if (vs) vkDestroyShaderModule(dev, vs, NULL);
    if (ps) vkDestroyShaderModule(dev, ps, NULL);
}


// Faithful-ish emulator replication with toggles.
static int g_push_desc = 1;
static int g_heap = 0;
static int g_dyn_srt = 0;
static int g_depth = 0;

static VkDescriptorSetLayout make_dsl2(VkDevice dev, const Bind* bs, uint32_t n,
                                       VkShaderStageFlags vs_flags, VkShaderStageFlags ps_flags,
                                       int is_heap) {
    VkDescriptorSetLayoutBinding* v = calloc(n, sizeof(*v));
    for (uint32_t i = 0; i < n; i++) {
        v[i].binding = bs[i].bind;
        v[i].descriptorType = bs[i].type;
        v[i].descriptorCount = bs[i].count;
        v[i].stageFlags = bs[i].set == 0xFFFFFFFF ? VK_SHADER_STAGE_ALL
                        : (bs[i].set == 1 ? vs_flags : bs[i].set == 2 ? ps_flags
                           : vs_flags | ps_flags);
    }
    VkDescriptorSetLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (!is_heap && g_push_desc)
        ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    ci.bindingCount = n; ci.pBindings = v;
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorSetLayout(dev, &ci, NULL, &l);
    if (r != VK_SUCCESS) { fprintf(stderr, "dsl2 failed %d\n", r); exit(3); }
    free(v); return l;
}

static void test_emu(const char* name, VkDevice dev, const char* vs_path, const char* ps_path,
                     const Bind* bs, uint32_t nbind) {
    VkShaderModule vs = vs_path ? mkmod(dev, vs_path) : VK_NULL_HANDLE;
    VkShaderModule ps = ps_path ? mkmod(dev, ps_path) : VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = make_dsl2(dev, bs, nbind,
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, 0);
    VkDescriptorSetLayout layouts[2];
    layouts[0] = dsl;
    uint32_t nlayouts = 1;
    if (g_heap) {
        Bind hb = {0xFFFFFFFF, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 65536};
        layouts[1] = make_dsl2(dev, &hb, 1, VK_SHADER_STAGE_ALL, VK_SHADER_STAGE_ALL, 1);
        nlayouts = 2;
    }
    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = nlayouts; pci.pSetLayouts = layouts;
    pci.pushConstantRangeCount = 1; pci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &pci, NULL, &pl);

    VkPipelineShaderStageCreateInfo stages[2] = {};
    uint32_t n = 0;
    if (vs) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[n].module = vs; stages[n].pName = "main"; n++; }
    if (ps) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[n].module = ps; stages[n].pName = "main"; n++; }
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vw = {0, 0, 1, 1, 0, 1};
    VkRect2D sc = {{0, 0}, {1, 1}};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vw, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
        .depthClampEnable = VK_TRUE};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = g_depth ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba[2] = {};
    for (int i = 0; i < 2; i++)
        cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = g_depth ? 2 : 1, .pAttachments = cba};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkFormat cfs[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT};
    VkFormat df = g_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = g_depth ? 2 : 1, .pColorAttachmentFormats = cfs,
        .depthAttachmentFormat = df,
        .stencilAttachmentFormat = VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &ri, .stageCount = n, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = g_depth ? &ds : NULL,
        .pColorBlendState = &cb, .layout = pl};
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(dev, g_pc, 1, &pi, NULL, &pipe);
    printf("%-14s -> %d\n", name, (int)r);
    if (vs) vkDestroyShaderModule(dev, vs, NULL);
    if (ps) vkDestroyShaderModule(dev, ps, NULL);
}


// Exact replay of a dumped pipefail state.
static void test_real(const char* name, VkDevice dev, const char* vs_path, const char* ps_path,
                      const Bind* bs, uint32_t nbind,
                      int ncolors, const VkFormat* cfs, VkFormat df, VkFormat sf,
                      VkPrimitiveTopology topo) {
    VkShaderModule vs = vs_path ? mkmod(dev, vs_path) : VK_NULL_HANDLE;
    VkShaderModule ps = ps_path ? mkmod(dev, ps_path) : VK_NULL_HANDLE;
    printf("%-14s dsl...
", name);
    VkDescriptorSetLayout dsl = make_dsl2(dev, bs, nbind,
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, 0);
    printf("%-14s layout...
", name);
    // g_push_desc=1 gives PUSH_DESCRIPTOR flag like the emulator
    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1; pci.pSetLayouts = &dsl;
    pci.pushConstantRangeCount = 1; pci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &pci, NULL, &pl);

    VkPipelineShaderStageCreateInfo stages[2] = {};
    uint32_t n = 0;
    if (vs) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[n].module = vs; stages[n].pName = "main"; n++; }
    if (ps) { stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
              stages[n].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[n].module = ps; stages[n].pName = "main"; n++; }
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = topo};
    VkViewport vw = {0, 0, 1, 1, 0, 1};
    VkRect2D sc = {{0, 0}, {1, 1}};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc =
        {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT, NULL, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = &dcc, .viewportCount = 1, .pViewports = &vw, .scissorCount = 1, .pScissors = &sc};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT rdc =
        {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT, NULL, VK_TRUE};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvs =
        {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT, &rdc,
         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT};
    rdc.pNext = &pvs;
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = &rdc, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
        .depthClampEnable = VK_TRUE};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba[4] = {};
    for (int i = 0; i < 4; i++)
        cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = ncolors, .pAttachments = cba};
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = ncolors, .pColorAttachmentFormats = cfs,
        .depthAttachmentFormat = df, .stencilAttachmentFormat = sf};
    VkDynamicState dyn[18] = {
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
        VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS};
    VkPipelineDynamicStateCreateInfo dsi = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 18, .pDynamicStates = dyn};
    VkGraphicsPipelineCreateInfo pi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &ri, .flags = 0, .stageCount = n, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds,
        .pColorBlendState = &cb, .pDynamicState = &dsi, .layout = pl};
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(dev, g_pc, 1, &pi, NULL, &pipe);
    printf("%-14s -> %d\n", name, (int)r);
    if (vs) vkDestroyShaderModule(dev, vs, NULL);
    if (ps) vkDestroyShaderModule(dev, ps, NULL);
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* mode = argc > 1 ? argv[1] : "pairA";
    const char* dir = argc > 2 ? argv[2] : ".";
    char vs8997[512], vs6a8[512], psad5[512], ps49[512], tvs[512], tps[512];
    snprintf(vs8997, 512, "%s/fail_VS_8997d5df018eb429.spv", dir);
    snprintf(vs6a8, 512, "%s/fail_VS_6a8f451ad553b2e1.spv", dir);
    snprintf(psad5, 512, "%s/fail_PS_ad5039bf1558a79c.spv", dir);
    snprintf(ps49, 512, "%s/fail_PS_4945f0422d3a83d8.spv", dir);
    snprintf(tvs, 512, "%s/trivial.vert.spv", dir);
    snprintf(tps, 512, "%s/trivial.frag.spv", dir);

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "spvtest", .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { fprintf(stderr, "no instance\n"); return 1; }
    uint32_t np = 0;
    vkEnumeratePhysicalDevices(inst, &np, NULL);
    VkPhysicalDevice phys[4];
    vkEnumeratePhysicalDevices(inst, &np, phys);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys[0], &props);
    printf("device: %s\n", props.deviceName);

    // enable everything supported, chained
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary =
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeaturesKHR ext_types =
        {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 feat2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    f11.pNext = &f12; f12.pNext = &f13; f13.pNext = &bary;
    bary.pNext = &ext_types;
    vkGetPhysicalDeviceFeatures2(phys[0], &feat2);

    const char* want[] = {
        VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
        "VK_AMD_gpu_shader_half_float",
        VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME,
        VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,
        VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
        VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
        VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
    };
    uint32_t next_ = 0; const char* en[8] = {};
    for (int i = 0; i < 7; i++) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(phys[0], NULL, &ne, NULL);
        VkExtensionProperties* ep = malloc(ne * sizeof(*ep));
        vkEnumerateDeviceExtensionProperties(phys[0], NULL, &ne, ep);
        for (uint32_t j = 0; j < ne; j++)
            if (!strcmp(ep[j].extensionName, want[i])) en[next_++] = want[i];
        free(ep);
    }
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &feat2,
        .enabledExtensionCount = next_, .ppEnabledExtensionNames = en};
    VkDevice dev;
    VkResult dr = vkCreateDevice(phys[0], &dci, NULL, &dev);
    printf("device create -> %d, exts:", (int)dr);
    for (uint32_t i = 0; i < next_; i++) printf(" %s", en[i]);
    printf("\n");
    if (dr != VK_SUCCESS) return 1;

    // optional: load emulator's driver pipeline cache blob and use it
    VkPipelineCache pc = VK_NULL_HANDLE;
    if (argc > 3) {
        size_t cn; uint32_t* cdata = load_spv(argv[3], &cn); // raw bytes, n*4 may over-read tail
        // load_spv reads whole file; words = bytes/4 rounded down by fread count -- fine
        VkPipelineCacheCreateInfo cci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .initialDataSize = cn * 4, .pInitialData = cdata};
        VkResult cr = vkCreatePipelineCache(dev, &cci, NULL, &pc);
        printf("pipeline cache from %s (%zu bytes) -> %d\n", argv[3], cn * 4, (int)cr);
        free(cdata);
    }

    g_pc = pc;

    Bind bA[] = {{0,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{0,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {0,10,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},{0,17,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {0,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},{0,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},
        {0,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    Bind bB[] = {{0,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{0,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {0,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},{0,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7},
        {0,63,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,3},{0,70,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,2},
        {0,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    Bind bTvs[] = {{0,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{0,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {0,10,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},{0,17,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {0,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    Bind bTps[] = {{0,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7},{0,63,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,3},
        {0,70,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,2},{0,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    Bind bEmpty[] = {};


    // stage selector in .set: 1=VS, 2=PS, 3=both
    Bind eA[] = {{1,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{1,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {1,10,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},{1,17,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {1,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},
        {2,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},{2,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
    Bind eB[] = {{1,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{1,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
        {1,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},
        {2,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7},{2,63,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,3},
        {2,70,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,2},{2,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};


    if (!strcmp(mode, "realA") || !strcmp(mode, "realB") || !strcmp(mode, "realAll")) {
        g_push_desc = 1; g_pc = VK_NULL_HANDLE;
        // exact pipefail bindings (stage selector: 1=VS,2=PS)
        Bind rA[] = {{1,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{1,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
            {1,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},
            {2,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},{2,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
        Bind rB[] = {{1,0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},{1,3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1},
            {1,55,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1},
            {2,60,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7},{2,63,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,3},
            {2,70,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,2},{2,115,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
        VkFormat cfa[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8_UNORM};
        if (!strcmp(mode, "realA") || !strcmp(mode, "realAll"))
            test_real("realA", dev, vs8997, psad5, rA, 5, 0, cfa,
                      VK_FORMAT_D16_UNORM, VK_FORMAT_UNDEFINED, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
        if (!strcmp(mode, "realB") || !strcmp(mode, "realAll"))
            test_real("realB", dev, vs6a8, ps49, rB, 7, 2, cfa,
                      VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
        return 0;
    }

    if (!strncmp(mode, "emu", 3)) {
        int variant = mode[3] ? mode[3] - '0' : 0;
        if (variant > 9) variant = (mode[3]-'0')*10 + (mode[4]-'0');
        g_push_desc = variant & 1; g_heap = (variant >> 1) & 1;
        g_dyn_srt = (variant >> 2) & 1; g_depth = (variant >> 3) & 1;
        for (int i = 0; i < 7; i++) {
            if (g_dyn_srt && (eA[i].bind == 55 || eA[i].bind == 115))
                eA[i].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            if (g_dyn_srt && (eB[i].bind == 55 || eB[i].bind == 115))
                eB[i].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        }
        printf("variant push=%d heap=%d dyn=%d depth=%d\n", g_push_desc, g_heap, g_dyn_srt, g_depth);
        test_emu("emuA", dev, vs8997, psad5, eA, 7);
        test_emu("emuB", dev, vs6a8, ps49, eB, 7);
        return 0;
    }

    if (!strcmp(mode, "pairA")) test_pipe("pairA", dev, vs8997, psad5, bA, 7);
    else if (!strcmp(mode, "pairB")) test_pipe("pairB", dev, vs6a8, ps49, bB, 7);
    else if (!strcmp(mode, "vsA")) test_pipe("vsA+trivPS", dev, vs8997, tps, bTvs, 5);
    else if (!strcmp(mode, "vsB")) test_pipe("vsB+trivPS", dev, vs6a8, tps, bTvs, 5);
    else if (!strcmp(mode, "psA")) test_pipe("trivVS+psA", dev, tvs, psad5, bTps, 4);
    else if (!strcmp(mode, "psB")) test_pipe("trivVS+psB", dev, tvs, ps49, bTps, 4);
    else if (!strcmp(mode, "all")) {
        test_pipe("pairA", dev, vs8997, psad5, bA, 7);
        test_pipe("pairB", dev, vs6a8, ps49, bB, 7);
        test_pipe("vsA+trivPS", dev, vs8997, tps, bTvs, 5);
        test_pipe("vsB+trivPS", dev, vs6a8, tps, bTvs, 5);
        test_pipe("trivVS+psA", dev, tvs, psad5, bTps, 4);
        test_pipe("trivVS+psB", dev, tvs, ps49, bTps, 4);
    }
    return 0;
}
// MARKER_TEST
