#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(){
    VkApplicationInfo app={VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="x",.apiVersion=VK_API_VERSION_1_1};
    VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VkInstance i; vkCreateInstance(&ici,0,&i);
    uint32_t n=0; vkEnumeratePhysicalDevices(i,&n,0); VkPhysicalDevice p[4];
    vkEnumeratePhysicalDevices(i,&n,p);
    n=0; vkEnumerateDeviceExtensionProperties(p[0],0,&n,0);
    VkExtensionProperties* e=malloc(n*sizeof(*e));
    vkEnumerateDeviceExtensionProperties(p[0],0,&n,e);
    for(uint32_t k=0;k<n;k++) printf("%s\n",e[k].extensionName);
    return 0;
}
