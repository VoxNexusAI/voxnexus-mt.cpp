// minimal use of the voxnexus-mt C API: load the model once, translate several texts, free
//
// usage: voxnexus-mt-simple MODEL.gguf

#include "voxnexus-mt.h"

#include <stdio.h>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }

    struct voxnexus_mt_params params = voxnexus_mt_default_params();

    voxnexus_mt_context * ctx = NULL;
    enum voxnexus_mt_status st = voxnexus_mt_init(argv[1], &params, &ctx);
    if (st != VOXNEXUS_MT_OK) {
        fprintf(stderr, "init failed (%s): %s\n", voxnexus_mt_status_str(st), voxnexus_mt_last_error());
        return 1;
    }

    const char * requests[][3] = {
        // text, source, target
        { "请问最近的地铁站在哪里？",             "zh", "en" },
        { "The museum is closed on Mondays.", "en", "zh" },
    };

    int ret = 0;
    for (size_t i = 0; i < sizeof(requests)/sizeof(requests[0]); ++i) {
        struct voxnexus_mt_result res;
        st = voxnexus_mt_translate(ctx, requests[i][0], requests[i][1], requests[i][2], &res);
        if (st != VOXNEXUS_MT_OK) {
            fprintf(stderr, "translation failed (%s): %s\n", voxnexus_mt_status_str(st), voxnexus_mt_last_error());
            ret = 1;
            continue;
        }
        printf("[%s -> %s] %s\n", requests[i][1], requests[i][2], res.text);
        voxnexus_mt_result_free(&res);
    }

    voxnexus_mt_free(ctx);
    return ret;
}
