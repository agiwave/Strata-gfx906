/* src/backends/ace/ace_kernels_tq.c - Strata 推理算子的 ACE_KERNEL 移植（按功能域拆分）。
 * 本文件只含 ACE_KERNEL 与 getter，公共设备库统一由 ace_kernels.c 注入，
 * 保证跨翻译单元的 helper 注册顺序与单一文件实现完全一致。 */
#include "ace.h"
#include <math.h>

/* ============================================================================
 * 9b: TQP-149 down_multi (Gyro-L pair trellis) + i8_put_record 直拷
 *
 * 容量策略：tq_lut_i8 码表 2048 项 (8192 hex chars) 以字符串字面量嵌入
 * ACE_KERNEL 源码内本地块。ACE 的 JIT helpers_len = 32768 + Σ(本地块源码+32)，
 * 本地块自动扩容设备库注入预算，避免 strata_ace_ext 溢出（emit 静默截断）。
 * 逗号约束：ACE_KERNEL 宏实参内花括号不保护顶层逗号，故码表用 hex 字符串
 * （预处理原子 token）而非初始化列表。
 * 依赖方向：本地块注入在设备库之前 → 不调用 strata_ace_dp4a/ld_u16 等库函数，
 * 全部内联（dp4a 字节循环、LE u16 位读）；仅用 k_* 前缀内建。
 * ============================================================================ */
ACE_KERNEL(ace_native_down_multi_tq,
    unsigned short strata_ace_tq_lut_at(int i) {
        const char* hx =
            "ecd627f276d3ed2ef8152e1f25eb1bdbed2730e3e41a2dd51ec70df8fef80b4f"
            "16bb16cfe9eb2415d155d8f541f8361e41f3cf1cf72dedee13f60906120813e7"
            "1dd92a07263aea05160ef2f2d3ccd0da430d35f61623d5f30b36e158fa0406ef"
            "e0f5fc273b14f91ef3fb0701ebe2ff0a0fbc240623030304d502320f27ec13da"
            "d206d80e13ca11eb04080d0f3a04cb19dd20d9e324ffed120803f20dede215eb"
            "1615f51c95fde80af208fa11fceedd190b180747fb12fcfbf4fe2a20f5fae0f8"
            "3a2913ddf2edd10301cbe322031efa6f07f5d3120b0311edf318d537d60c1019"
            "04141010df000c01ef0312ef25200fac38f823c01bd300fbf3e9f711ff19e8da"
            "21d80a04d2ddd1e1ebf7d3f5d20a3d1f1f1802f31b400c2af405e2d726fbf918"
            "2af601facc11f0dcfb0605e110db0310559c19d9d22d22fac041fb1f10d6ffeb"
            "2823680bdbe90beafce8e00c16f30123f3fd2eeef40c070d1b15f5e4ff382227"
            "fa4be7e62ad12010d9d40de7cff0d4e7091ef0a40f0900f709eaeaf8061430ff"
            "2f01d215f8f1f5e8b1ed0fd4360d22d00e1b470903d3261bff0edbdbf600060a"
            "fb4308e5da2fdddd1b391812272dcceef120e4efe60e0af4c60ad8ec0ff5d8ef"
            "16c82b371fe3f0c4154504fcf3dc020ae02106c2f21ad3eb221b0f12312e01f0"
            "ccfff1f4db13eb190ad1f51e041600fd1ff00318e3e3fbd3e510040fe5d4092b"
            "e728ecfdf2d0f6bb040c17ed34ed134dfee6faf3f4b528110006e208efe63511"
            "eeaf03d0ed000cf6fc1109dc052b0eb540fc3525f4d62f28063905eb03f0f3f9"
            "0af19be824df0ccb49afc70506d004f40b2305079b21e1250109520f0605fd03"
            "c2e1cdfbe3fbc82818d2014116f1bae101e52ff3fed72f582c31fefcf61388eb"
            "28c9fafecb03e1cf1ac52ce00bf6be11f0ec1e071bf2f41325f8390002ee15f9"
            "3ad217df04deecf824b9f8f3f229f310caf907e7f01bcef84aeae7f4f41c15d4"
            "03e7ede4fd0212d4bffe230de504f914c307fffe13fc0a28fd1dfa54e7f91802"
            "ef47f7e9e800d6f904e53409f300d806ddef3b9fcc2d0715eb000f3514fd2bf0"
            "08175ec1f737eee9b30d46f523e61bebf031fb0b22edfc000519eb023be130ed"
            "b9f9da4f1c09d81412dfd83cfc08ee24ec0d0cefde0d18f324f9f1040b071529"
            "c3142fc0fc192ccdd09029fbf1111b4fbeed31ead1e5f0d6cff4feec10406e2a"
            "faf9febdb9d70ef206e5f0150617f7d82310e414121dff02f71d269c1bfacc0e"
            "0a631f1b0f1f27da411bc21ae9f0c8c4fff2f420f036db0a13e5ebf4393004f0"
            "dbfe2ce4d6dbe0e3e91afd0fc8eaddd00be80ee4f82223ee3319ed1a090a234c"
            "decc00e7f2eae01118f7b05a03241bde190e0ef421e9fbe107fa2116f5112927"
            "3deafb301125fd091a1e07e31b0ae8f20eda0cee1ad00f1d14f2f4f70f061215"
            "02f1efe0e21512f202120cfe1be9edf43fbaef1e1eecf1fc21e416f6b3e5d1f7"
            "bfe7db101bf83202ed1e1a13f22510e4fbe6fb15ef110c17021c1e0f10ff5df0"
            "1b04ffdb0ec709efd5f7f6fde5edd5ff2633080021fe00e9f416edf1040101d6"
            "e5200cf1f60efbefb5cc31f131fc1ddf06a90c0df2f7f81a4604d6ed171efdcb"
            "fb1c0dfce5d1d50f26dd030be82bfeeaf9c5ab0b0707f1e810220720df1ed71d"
            "17e9e5060cfafd14f2efe1e60e08abfcf11cdef7f5c4db2423dafb17f50fdaf4"
            "381b0abff31207ebd2ef511800d90210fffa2df7f6edf30e0efa0ffedc2ceae8"
            "0723fca7d4d7311df3e60a0201f9c24ef4f01a26fa080e214aff22f00532e8e9"
            "e624fd16e7c12c09c3f506ed091cf52a022d2b171bf61ffd00d211e9b1dd1631"
            "ff2ebfc717eb3e0c2af820db07d60a3b1132ef08000f10f338b013eb1ff7e706"
            "12c60bc4deed48d4fbf3e5feeb2119ec38f4e51236bce6f2fbeaf7022fe71bcd"
            "12f7232b23f6f0cd0230de31f20b2dc706d903f8eefef407f50a17e6c7f203d9"
            "4134e3eb03091c47ea1ed921213514d1321430dfe80fed0709310ae629e5cdea"
            "a204d0d004f2cd242e0bf4f5f6f8f9fa16f828d61c17d7012bd9f4eef60c0bf7"
            "131317ef1fff24fc0302f8e3e102d725e229d0ec2b11b2f5092301ea11d13938"
            "21f7c9fd0119f0fef646fa23e50be2062f12f109e81f00f1ec0f26d311270404"
            "0afe43e9dc03c9f50b091e0a070b1835ed400b2ee20b100bdee608fb220019d5"
            "e8b4d745ee210e1302010d1dbe0a45cbffdec932e3fe4df20ff8e4f708251be6"
            "14dfb5c0efee011346ef65fc231e20e6e6fbf42d2fd114074b0de40ee2fca1f7"
            "493bfd2d00154add19f91104f3058111fff004dcca0a2706fd3df12d11f51111"
            "04d7f9e8f2d31beecf0c0c112501d5210b051c1c36e423c60f2ad6c615202009"
            "e409e6c6eb64b61c07f205f5ed0b2daa24f1f7eb210303fde6ddfbce33db3f25"
            "e1c43fee4c1fe31f26eefae4141927fdd4d3d3fcec2bd51403f6cf330d09f2e4"
            "c30e09fc10fa08e93716f2f41302000d2addf1f1ecec0c1fd5b916d928e00107"
            "52d8f0c935f10af22508e4f2dfd914351fe90e1516e13f40ea3acf17f9f7051b"
            "4cf91e2117185128e20d192420f51b29ef850d03d4f92cfa25d7090ff5254d07"
            "4201ff03ed142007e3dddfe0010f2ff63601d2f2e4260329c2bc0ec2fd0729bc"
            "023b1c0fbd051311fe21e9e115034b140011e8041a0c121738e9dac015e6fef4"
            "0a00e3f8f1e108e1f3bf08ff2db5f2ffd9e9f804040ac127098ed224180ffe15"
            "d61af698c302ebdb06e912fe0804ec3205e7bd18f71bf106c6affcfc0321dd1c"
            "14f43cf1c71c27870125d00fb926aa390a2028f604bd11f9dba43708fe00f123"
            "e9f502e8fe1159fe140921a7f102cc15d6fc1b2d23eb0528dd10ef05290f435d"
            "20f9de05edfa2a450120a8f0052ed6eaeb07d013b90ddd08b714142595cff810"
            "1dfe01ecd30d39eeaf0418f11d0505f91706040de01408ee20eee711041d127a"
            "fb0decf0d1e964e2090ea71e061045122be70de9101610ec0e0df82a26e5fdd1"
            "fb0212e1cae52b0c250b2aea260f412c140f051ffafb1a08f2160b13eccccea2"
            "cccceb16fa1a0a0ddaf1f5fce8ca4fe3b347c6610a08f60ff7f61d35ffe8e90d"
            "08f9203bef1930d8dcb9e00e0d01010ce8f719eed704120fee1cff2100eefcf9"
            "fc0ffbb75d0809f1e62feafc0e3a6cebf5dd0b1d2cf401fffe1b26cee6ef0aee"
            "ea2f16a5a72a33f9d8f2e6aa2f17f5c8ece70c1be9fb19e7fac9e59a18291401"
            "22f4e0fe0fe9f408d6e0110219eaead819c0fd0d771413572e1aeef8fb352205"
            "1dea2cfc09f5f43b1219ddfcea11f8ed0febe84e4719dff1fddde818323ade28"
            "34eaf118dd0be61ad507e92506d4d9d8e6f7e0dcea0eccf6fad91f05e538c21f"
            "c4fd02fc943251ccda1dd72c0f0e1916da032628390bfb5f33e631f80336dcfa"
            "bd20e4da2213201e0117ebd10e46fdf0c813100c290210e8100616e4f5ea0df0"
            "1dee0911f41a1ebd001ed1fe0b4008fd22d41d1e12e3e81c3c08000aff1d2424"
            "ef271417e417faece21c571f060edcf815e8e61758e307f4e1e9270cdaf6fe31"
            "e9020522080af6d01cf40ed70e24ed18693ec70f2517f83ee2eef916f4d9f813"
            "4827eff2d21af909031af43433cb17fbe7ffd020ff17d5315c2cca07defaeaf2"
            "2d061a112914cf01e9cfe1f00be1afd4fdf4efb9f7aef1131be4100819001af6"
            "34e1dcf2494908cd172d004722fce03627153543f920fadc2c03e2c9e213fbdf"
            "f9ef35fb1ddc04e30ef713cefeeee51d071b0da00e0b034efbf5cee6fcff03fa"
            "3fc414ef07def30a09f7f00ef733060c0813ea145b14faf1140dffb0d9cbeedd"
            "ef3b122bfdfed901ef13b9e9f71f17975407131b1de5f61a2b2beff50102d80b"
            "f70af4ccfd17fef6090c150a04ec0ce52512130cd8f804ee0ddc0612e6010603"
            "29f1cf4af4e222e1e2f4200102c2f80b11fc05f3fa28f51838d80c0830083bcb"
            "ff05f906060024b1ec091113001b02b7fec70eef09b9161a17ccbef4e7e31904"
            "e3e729f41c0c1b201af015fbedf60cd4fc0414b5e714e0490cebb49ee5e500f8"
            "c6dcdc00eeebff0806580af9ee15e52bff2309d316c4160ce834bed006dc29e2"
            "dbebc3f0fa0b08f7e4e90ffc20fb2efe06f6eafe1a1a2d6a3305030f0307f1e5"
            "07f0e22ecf28d8cfcad80de240150e101e30f902bd2ef9bf1808ee0dfee2d428"
            "eefce1bff9e12bed03e114ed1af4b7063c180e059612fbf73cf6fa000ce3e70b"
            "00ced5f0f303ae160f02ccf2234209e8ebeaefeac5e6f0f6f24e26001a02c337"
            "19fbe009063f002bf000071d0d31e02cda28f40dee0f24f3e8f0fd0b04cd04e9"
            "29fdf8fe54f7f6220bfce0f31fe128180b0e18ddf3231322fd05e9d40efe029e"
            "f7db1239f4f31d00fdf2fe26d517e400101be0efb8b21611f9250e00e9460625"
            "08110d122df1f9f5f6e607c6ec10c42d0fdefde02c24181942dd3321fcda06fc"
            "c7eefce40919defe2c3fc717fdc2eff00ff1f31415dceb0bd9de09e300280502"
            "def40719130322dde9e514e3ecc6fa0f0df5181c19e203c710f7d23e3f10f608"
            "ca42fb2a13e90cf31bd7173aecdff10fdafc12f413f0f9fce5f9eaeec5cc26f5"
            "b8f10412e4780106f8de1ed6f2403a4d151d5a521a30f6f2dd150e27f0f80d06"
            "181413f9f616dffcff0c163fb22e11001b00da07eed95fd5d8e6a9e5f4dfdbe5"
            "e2b8563bcb20392350ffcfc717dbe0ec17f9641cfdf60a0b1405a7c911e6ec24"
            "f72422080fe600f540d43f041f2b102e09dfee2a1120e916f1d9fc1b06f21604"
            "2b001f0ce310f9ea1bb64b3008d9ee090b25fed4ffe4fb09f705e200f7304421"
            "1609ecf213d74bc0e3423234f21e1e03fd121b06ea280a15e10410d9df02142e"
            "e2f612fbef17f9d6e6eb0d2d2efa0d19271dcffe1ed30c0b072803ea0eed1cf0"
            "d2c0edc0072e09f30808b3fe280a180d03ff1df610e2f7fbfefa23cbdeea1ecf"
            "c4d514f707b2050846e4cfd5dd12e0072f04f8001906e5cd26e235d0dc05210e"
            "cde205fd01f7e922df172d14db0df72740e40c15ddd6d817965210cb08ec19e5"
            "45fb302318f5e6e8000022f2d809f6f6020dd1fb2debf6e0e304d3afa312eed3"
            "0bde3cfbb838dbe002e3e4fcf6f40e1715ff0bece0d3f7183a0f120b0c04db16"
            "29ff20de2024a3da2221f2fa180be2e0ce051a18000802de1965e73e15f5fd23"
            "fa2de6d7320c32f407090bdb24e814e1cc39f7cc0ad6ce092edcc80123e4e609"
            "20ebe5f434fee9bbeed0e9defc25f80d06fef9121ef4ed05fc212a1b28e7eb12"
            "ea091e151bfd1726110905f7f5141ce2cdddf6d30034f91b1de7f427100135c5"
            "e9130cffc0dbdde3130a11f033d5e1191c233604c3eb1efb021552ec27f0131f"
            "e6e0fa39da1aebfa100406ca16d7141510ee080613fff7f9050bccba0fce1cfc"
            "fa0d02f519aff606ddc60104f501a4b7dbee130606f81c02c7231e1218212e0e"
            "221828eec9d2d20126e9e8fd1513e1fa05ff01dcfbfd070f420728c319fe2330"
            "0ac90ddfeb1c201321580fe00b10220b13c0d31d02fe16ede4021e2738fd27f9"
            "ee023ae6e433c0f9dd41ff131d192d4dee57d405f9e6ec3605faf4301fccfe29"
            "e3f278fa0dd1120d03260306d8fbd5e42905d8fec8e11ec2ddf62604deb01df2"
            "f6141c110735d50adc390bd9c6f9d8111601f6ef0a171acab122fcd70afadf1b"
            "f4ecefe3fceb342af0fa0cce1607f6031ae0daf9f80700e137defe1ff9d13cdb"
            "ba00ef0be13b1df900f3db34e7edd8633d0016fde9071014de24f1de17ff20f2"
;
        const char* p = hx + i * 4;
        unsigned int v = 0;
        for (int j = 0; j < 4; ++j) {
            char c = p[j];
            unsigned int d = (c >= '0' && c <= '9') ? (unsigned int)(c - '0')
                         : (c >= 'a' && c <= 'f') ? (unsigned int)(c - 'a' + 10) : 0u;
            v = (v << 4) | d;
        }
        return (unsigned short)v;
    }
    float strata_ace_tq_dot7(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        /* block_tqp7: {u16 d; u8 qs[56]} = 58B; K=7, NB=56, NW=8 */
        const unsigned char* b = row + (size_t)kbx * 58;
        const unsigned char* qs = b + 2;
        const int lane = iqs / 4;
        const int pidx = (7 - lane) * 7;
        /* 8-byte window → u64 */
        unsigned long long w = 0;
        for (int j = 0; j < 8; ++j) {
            const int idx0 = pidx + j;
            w |= ((unsigned long long)qs[idx0 < 56 ? idx0 : idx0 - 56]) << (8 * j);
        }
        /* 65th bit (i8 = pidx+8) for K=7 */
        const int i8 = pidx + 8;
        const unsigned int hi = (unsigned int)qs[i8 < 56 ? i8 : i8 - 56];
        /* 8 states: 16-bit fields at bit (7-i)*K */
        unsigned int s0 = 0;
        unsigned int s1 = 0;
        unsigned int s2 = 0;
        unsigned int s3 = 0;
        unsigned int s4 = 0;
        unsigned int s5 = 0;
        unsigned int s6 = 0;
        unsigned int s7 = 0;
        {
            const int sh0 = 49; /* (7-0)*7=49 */
            const unsigned int lo0 = (unsigned int)(w >> sh0);
            const unsigned int top0 = (sh0 > 48) ? (hi << (64 - sh0)) : 0u;
            s0 = (lo0 | top0) & 0xFFFFu;
        }
        {
            const int sh1 = 42; /* (7-1)*7=42 */
            const unsigned int lo1 = (unsigned int)(w >> sh1);
            const unsigned int top1 = (sh1 > 48) ? (hi << (64 - sh1)) : 0u;
            s1 = (lo1 | top1) & 0xFFFFu;
        }
        {
            const int sh2 = 35;
            const unsigned int lo2 = (unsigned int)(w >> sh2);
            const unsigned int top2 = (sh2 > 48) ? (hi << (64 - sh2)) : 0u;
            s2 = (lo2 | top2) & 0xFFFFu;
        }
        {
            const int sh3 = 28;
            const unsigned int lo3 = (unsigned int)(w >> sh3);
            const unsigned int top3 = (sh3 > 48) ? (hi << (64 - sh3)) : 0u;
            s3 = (lo3 | top3) & 0xFFFFu;
        }
        {
            const int sh4 = 21;
            const unsigned int lo4 = (unsigned int)(w >> sh4);
            const unsigned int top4 = (sh4 > 48) ? (hi << (64 - sh4)) : 0u;
            s4 = (lo4 | top4) & 0xFFFFu;
        }
        {
            const int sh5 = 14;
            const unsigned int lo5 = (unsigned int)(w >> sh5);
            const unsigned int top5 = (sh5 > 48) ? (hi << (64 - sh5)) : 0u;
            s5 = (lo5 | top5) & 0xFFFFu;
        }
        {
            const int sh6 = 7;
            const unsigned int lo6 = (unsigned int)(w >> sh6);
            const unsigned int top6 = (sh6 > 48) ? (hi << (64 - sh6)) : 0u;
            s6 = (lo6 | top6) & 0xFFFFu;
        }
        {
            const int sh7 = 0;
            const unsigned int lo7 = (unsigned int)(w >> sh7);
            const unsigned int top7 = (sh7 > 48) ? (hi << (64 - sh7)) : 0u;
            s7 = (lo7 | top7) & 0xFFFFu;
        }
        /* LUT decode: 4 ints (8 weights) */
        int q0 = 0;
        int q1 = 0;
        int q2 = 0;
        int q3 = 0;
        {
            const unsigned int x0 = (s0 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s1 & 0x7FFFu) * 0x9e3779b1u;
            q0 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s2 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s3 & 0x7FFFu) * 0x9e3779b1u;
            q1 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s4 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s5 & 0x7FFFu) * 0x9e3779b1u;
            q2 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s6 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s7 & 0x7FFFu) * 0x9e3779b1u;
            q3 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        /* weight scale: LE u16 → f16 → f32 */
        const float d = k_f16_to_f32((unsigned short)((unsigned int)b[0] | ((unsigned int)b[1] << 8)));
        /* activation: block_q8_1 36B stride; l=iqs/4; b8 at (kbx*4 + l/2)*36 */
        const int l = iqs / 4;
        const unsigned char* b8 = xq + (size_t)(kbx * 4 + l / 2) * 36;
        /* qs at b8+4, int offset 4*(l&1) → byte offset 16*(l&1) */
        const unsigned char* qp = b8 + 4 + 16 * (l & 1);
        /* dp4a chain (inline, 4 pairs) */
        int sumi = 0;
        for (int ii = 0; ii < 4; ++ii) {
            const int a = (int)((unsigned int)qp[4*ii] | ((unsigned int)qp[4*ii+1] << 8)
                      | ((unsigned int)qp[4*ii+2] << 16) | ((unsigned int)qp[4*ii+3] << 24));
            const int bv = (ii == 0) ? q0 : (ii == 1) ? q1 : (ii == 2) ? q2 : q3;
            for (int j = 0; j < 4; ++j) {
                int va = (a >> (8 * j)) & 0xff;
                int vb = (bv >> (8 * j)) & 0xff;
                if (va >= 128) va -= 256;
                if (vb >= 128) vb -= 256;
                sumi += va * vb;
            }
        }
        /* activation scale */
        const float ds = k_f16_to_f32((unsigned short)((unsigned int)b8[0] | ((unsigned int)b8[1] << 8)));
        /* r.d * (ds * TQ_LUT_I8_SCALE) * (float)sumi — two independent multiplies, no FMA */
        return d * (ds * (3.984375f / 127.0f)) * (float)sumi;
    }
    void ace_native_down_multi_tq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        const bool valid_r = r < m.L.n_embd;
        const size_t off = (size_t)m.L.down_off + (size_t)(valid_r ? r : 0) * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 128);   /* TQP: qk=128 */
        const int ipb = 8;                        /* Fmt<149>::ipb */
        const int step = 4;                       /* Fmt<149>::step */
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        if (!valid_r) return;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; e += 4) {
                const int n = (e1 - e < 4) ? (e1 - e) : 4;
                for (int c = 0; c < n; ++c) {
                    const unsigned char* x = m.hq + (size_t)(e + c) * hstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * ipb; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        s += strata_ace_tq_dot7(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0)
                        m.out[(size_t)m.ent_dst[e + c] * (size_t)m.L.n_embd + r] = s;
                }
            }
        }
    }
)
ACE_KERNEL(ace_i8_put_record,
    typedef struct { unsigned int w[128]; } strata_ace_i8rec_t;
    void ace_i8_put_record(strata_ace_i8rec_t a, unsigned int* dst, int nw) {
        for (int i = LID_X; i < nw; i += 128) dst[i] = a.w[i];
    }
)

/* bf16_f32_mmvf_multi_kernel<256,2,true,false>（native_bf16.cu:155）：NT=2 的
 * bf16 权重 × f32 激活多 token GEMV。每块一行输出、256 线程，2 个 token 并行。
 * 原生 8 参 ABI：(x, ldx, w, y, ldy, n_in, n_tok, fast)，ldx/ldy 为 int64_t 按值。
 * GRID_T=false → token0=0；EXACT_T=true → 2 token 无条件处理。
 * 三分支：Q4W((fast&4)&&n_in==2048) / 2560 展开(fast&&n_in==2560) / 通用循环。
 * CHK 诊断分支省略（不影响输出）。
 * 归约：per-token 32-lane XOR 树 → shared partials[2][32]（8 warp）→ 32-lane XOR 树。
 * grid=(n_out,1,1), block=(256,1,1)。 */
ACE_KERNEL(ace_bf16_mmvf_multi256_nt2,
    void ace_bf16_mmvf_multi256_nt2(const float* x, long long ldx,
                                     const unsigned short* w, float* y,
                                     long long ldy, int n_in, int n_tok, int fast) {
        (void)n_tok;  /* EXACT_T=true: 2 tokens always processed */
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 64);  /* partials[2][32] flattened */
        if (t < 32) { partials[t] = 0.0f; partials[32 + t] = 0.0f; }
        BARRIER();
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float x0v[8];
            float x1v[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float x0v[10];
            float x1v[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                float wf0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                acc0 = k_fma(wf0, x[pair * 2], acc0);
                acc0 = k_fma(wf1, x[pair * 2 + 1], acc0);
                acc1 = k_fma(wf0, x[ldx + pair * 2], acc1);
                acc1 = k_fma(wf1, x[ldx + pair * 2 + 1], acc1);
            }
        }
        /* per-token warp sum + block reduce */
        acc0 = strata_ace_warp_sum_xor(acc0);
        acc1 = strata_ace_warp_sum_xor(acc1);
        if ((t & 31) == 0) { partials[t / 32] = acc0; partials[32 + t / 32] = acc1; }
        BARRIER();
        if (t < 32) {
            acc0 = strata_ace_warp_sum_xor(partials[t]);
            acc1 = strata_ace_warp_sum_xor(partials[32 + t]);
        }
        if (t == 0) {
            y[BID_X] = acc0;
            y[ldy + BID_X] = acc1;
        }
    }
)

/* bf16_f32_mmvf_multi_kernel<256,NT,true,false> 的 NT=3..6 实例（逐位镜像
 * nt2 的通用展开：每块一行输出、256 线程，权重读一次服务 NT 个 token）。 */
#define DEF_BF16_MMVF_MULTI(NT) \
ACE_KERNEL(ace_bf16_mmvf_multi256_nt##NT, \
    void ace_bf16_mmvf_multi256_nt##NT(const float* x, long long ldx, \
                                     const unsigned short* w, float* y, \
                                     long long ldy, int n_in, int n_tok, int fast) { \
        (void)n_tok; \
        const int t = LID_X; \
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in); \
        ACE_SHARED(float, partials, 256); \
        if (t < 32) { for (int k = 0; k < NT; ++k) partials[k * 32 + t] = 0.0f; } \
        BARRIER(); \
        float acc[NT]; \
        for (int k = 0; k < NT; ++k) acc[k] = 0.0f; \
        if ((fast & 4) != 0 && n_in == 2048) { \
            for (int qq = 0; qq < 4; ++qq) { \
                const unsigned int weight = weights2[t + qq * 256]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[(t + qq * 256) * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[(t + qq * 256) * 2 + 1], acc[k]); \
                } \
            } \
        } else if (fast != 0 && n_in == 2560) { \
            for (int qq = 0; qq < 5; ++qq) { \
                const unsigned int weight = weights2[t + qq * 256]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[(t + qq * 256) * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[(t + qq * 256) * 2 + 1], acc[k]); \
                } \
            } \
        } else { \
            for (int pair = t; pair < n_in / 2; pair += 256) { \
                const unsigned int weight = weights2[pair]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[pair * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[pair * 2 + 1], acc[k]); \
                } \
            } \
        } \
        for (int k = 0; k < NT; ++k) acc[k] = strata_ace_warp_sum_xor(acc[k]); \
        if ((t & 31) == 0) { for (int k = 0; k < NT; ++k) partials[k * 32 + t / 32] = acc[k]; } \
        BARRIER(); \
        if (t < 32) { for (int k = 0; k < NT; ++k) acc[k] = strata_ace_warp_sum_xor(partials[k * 32 + t]); } \
        if (t == 0) { for (int k = 0; k < NT; ++k) y[(size_t)k * (size_t)ldy + BID_X] = acc[k]; } \
    } \
)
DEF_BF16_MMVF_MULTI(3)
DEF_BF16_MMVF_MULTI(4)
DEF_BF16_MMVF_MULTI(5)
DEF_BF16_MMVF_MULTI(6)
#undef DEF_BF16_MMVF_MULTI

/* block_scores_kernel（qsa_select.cu:74）：QSA 块评分。每 warp 处理一个 block b，
 * grid=(ceil(reach/8), nq)、block=256（8 warp）。IDX_DIM=128、IDX_HEADS=4、R=4、
 * SCORE_WARPS=8、kStepCount=4（steps[qi*4+1]=n_kv、steps[qi*4+2]=n_bid）。
 * 每 head：4 元素点积 → 32-lane XOR 归约 → ReLU → 累加。
 * 尾块 b==n_bid 用 dead 键；n_kv%4!=0 时 +1e9。lane0 写出。 */
ACE_KERNEL(ace_block_scores,
    void ace_block_scores(const float* pooled, const float* dead, const float* q_idx,
                          const int* steps, long long max_blocks, float* out) {
        const long long qi = BID_Y;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long b = (long long)BID_X * 8 + (LID_X >> 5);
        if (b > n_bid || b >= max_blocks) return;
        const int lane = LID_X & 31;
        const float* key = (b == n_bid) ? dead : pooled + b * 128;
        const float kx = key[lane * 4];
        const float ky = key[lane * 4 + 1];
        const float kz = key[lane * 4 + 2];
        const float kw = key[lane * 4 + 3];
        const float* q = q_idx + qi * 512 + lane * 4;
        float score = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = q + h * 128;
            float d = kx * qh[0] + ky * qh[1] + kz * qh[2] + kw * qh[3];
            d = strata_ace_warp_sum_xor(d);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            if (b == n_bid && n_kv % 4 != 0) score += 1e9f;
            out[qi * max_blocks + b] = score;
        }
    }
)

/* block_scores_multi_kernel（qsa_select.cu:2664）：固定 grid 扫描全部 block，
 * 每个 (block, query) 与 block_scores_kernel 同序 4-head 点积 + XOR 归约 + ReLU。
 * native 9 参 ABI 经适配器展平为单个按值结构参数，规避 bool(1B) 与
 * QsaScoreRows(136B 按值) 的窄参 ABI 细节。grid=(256,1,1), block=256, shared=0。 */
ACE_KERNEL(ace_block_scores_multi,
    typedef struct {
        const float* pooled;
        const float* dead;
        const float* q_idx;
        const int* steps;
        int nq;
        long long max_blocks;
        float* out;
        int early_exit;
        const float* row_pooled[8];
        const float* row_dead[8];
        int srow_n;
    } strata_ace_bs_multi_t;
    void ace_block_scores_multi(strata_ace_bs_multi_t a) {
        const int nq = a.nq;
        const long long max_blocks = a.max_blocks;
        const int own = a.srow_n > 0;
        const int t = LID_X;
        ACE_SHARED(float, qs, 4096);
        ACE_SHARED(long long, s_nkv, 8);
        ACE_SHARED(long long, s_nbid, 8);
        if (!a.early_exit) {
            for (int i = t; i < nq * 512; i += 256) qs[i] = a.q_idx[i];
        }
        if (t < nq) {
            s_nkv[t] = (long long)a.steps[t * 4 + 1];
            s_nbid[t] = (long long)a.steps[t * 4 + 2];
        }
        BARRIER();
        long long top = 0;
        for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
        if (a.early_exit) {
            if ((long long)BID_X * 8 > top) return;
            for (int i = t; i < nq * 512; i += 256) qs[i] = a.q_idx[i];
            BARRIER();
        }
        const int lane = t & 31;
        const long long wstride = (long long)GRID_X * 8;
        for (long long b = (long long)BID_X * 8 + (t >> 5);
             b <= top && b < max_blocks; b += wstride) {
            for (int qi = 0; qi < nq; ++qi) {
                const long long n_bid = s_nbid[qi];
                if (b > n_bid) continue;
                const float* key;
                if (own) {
                    key = (b == n_bid) ? (a.row_dead[qi] + lane * 4)
                                       : (a.row_pooled[qi] + b * 128 + lane * 4);
                } else {
                    key = (b == n_bid) ? (a.dead + lane * 4)
                                       : (a.pooled + b * 128 + lane * 4);
                }
                const float kx = key[0];
                const float ky = key[1];
                const float kz = key[2];
                const float kw = key[3];
                const float* q = qs + qi * 512 + lane * 4;
                float score = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    const float* qh = q + h * 128;
                    float d = kx * qh[0] + ky * qh[1] + kz * qh[2] + kw * qh[3];
                    d = strata_ace_warp_sum_xor(d);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (b == n_bid && s_nkv[qi] % 4 != 0) score += 1e9f;
                    a.out[qi * max_blocks + b] = score;
                }
            }
        }
    }
)

/* block_topk_reg_kernel<33>（qsa_select.cu:1654）：QSA top-k 寄存器路径。
 * 每 query 一个 CTA（1024 线程 = 32 warp），每线程持有 PER=33 个 block 的保序 key，
 * 4 轮 8-bit radix select（每 warp 一份 256 bin 直方图，atomic_add 加权计数）得到
 * 第 width 大 cell 的阈值 thr，再按 thr 收集 >thr 与 =thr（平局取低索引）写出 ids。
 * 与原生逐位等价：order_key / warp 前缀和 / 直方图折合顺序 / 平局预算一致。
 * grid=(nq,1,1), block=(1024,1,1), shared_mem=0。 */
ACE_KERNEL(ace_block_topk_reg33,
    unsigned int strata_ace_order_key(float s) {
        const float v = s + 0.0f;
        if (!(v == v)) return 0u;
        union { unsigned int u; float f; } cvt;
        cvt.f = v;
        const unsigned int b = cvt.u;
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    int strata_ace_block_excl_scan(int v, int* s_warp, int* total) {
        const int tid = LID_X;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = k_shuffle_up_w(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) s_warp[warp] = x;
        BARRIER();
        if (warp == 0) {
            int w = s_warp[lane];
            int z = w;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = k_shuffle_up_w(z, o, 32);
                if (lane >= o) z += y;
            }
            s_warp[lane] = z - w;
            if (lane == 31) s_warp[32] = z;
        }
        BARRIER();
        const int r = s_warp[warp] + x - v;
        *total = s_warp[32];
        BARRIER();
        return r;
    }
    void ace_block_topk_reg33(const float* scores, const int* steps, long long max_blocks,
                              long long cap, int* ids) {
        (void)cap;
        ACE_SHARED(int, hist, 32 * 256);
        ACE_SHARED(int, s_warp, 33);
        ACE_SHARED(int, s_digit, 1);
        ACE_SHARED(int, s_above, 1);
        const long long qi = BID_X;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long width = (long long)st[3];
        int* out = ids + qi * cap;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        if (n_kv <= width) {
            for (long long j = t; j < n_kv; j += 1024) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + 1024 - 1) / 1024;
        const long long b0 = (long long)t * per;
        const long long b1 = (b0 + per < nb) ? (b0 + per) : nb;
        unsigned int key[33];
        for (int j = 0; j < 33; ++j) key[j] = (b0 + j < b1) ? strata_ace_order_key(sc[b0 + j]) : 0u;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = lane; i < 256; i += 32) hist[warp * 256 + i] = 0;
            BARRIER();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int j = 0; j < 33; ++j) {
                const long long b = b0 + j;
                if (b >= b1) break;
                const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
                if (w == 0) continue;
                if ((key[j] & hi_mask) == (prefix & hi_mask))
                    atomic_add(&hist[warp * 256 + ((key[j] >> shift) & 255)], w);
            }
            BARRIER();
            if (t < 256) {
                int s = 0;
                for (int w2 = 0; w2 < 32; ++w2) s += hist[w2 * 256 + t];
                hist[t] = s;
            }
            BARRIER();
            int v = 0;
            int x = 0;
            if (t < 256) {
                v = hist[0 * 256 + (255 - t)];
                x = v;
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = k_shuffle_up_w(x, o, 32);
                    if (lane >= o) x += y;
                }
                if (lane == 31) s_warp[warp] = x;
            }
            BARRIER();
            if (t < 256) {
                int inc = x;
                for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
                const int before = above + inc - v;
                if (before < width && (above + inc >= width || t == 255)) {
                    s_digit[0] = 255 - t;
                    s_above[0] = before;
                }
            }
            BARRIER();
            prefix |= (unsigned int)s_digit[0] << shift;
            above = s_above[0];
            BARRIER();
        }
        const unsigned int thr = prefix;
        const long long eq_budget = width - above;
        int gt = 0;
        int eq = 0;
        for (int j = 0; j < 33; ++j) {
            const long long b = b0 + j;
            if (b >= b1) break;
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            if (key[j] > thr) gt += w;
            else if (key[j] == thr) eq += w;
        }
        int tot = 0;
        const int eq_before = strata_ace_block_excl_scan(eq, s_warp, &tot);
        long long my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int)my_eq;
        long long wpos = strata_ace_block_excl_scan(sel, s_warp, &tot);
        long long eq_left = my_eq;
        for (int j = 0; j < 33; ++j) {
            const long long b = b0 + j;
            if (b >= b1) break;
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            if (key[j] > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
            } else if (key[j] == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                    out[wpos++] = (int)(b * 4 + c);
            }
        }
    }
)

/* block_topk_kernel（qsa_select.cu:103）：QSA top-k 参照 radix select。
 * 每 query 一个 CTA（256 线程），全 CTA 共享一份 256-bin 直方图，4 轮 8-bit
 * radix 定出第 width 大 cell 的阈值 thr，再按 thr 收集 >thr 与 =thr（平局低索引优先）。
 * 与 block_topk_reg_kernel<33> 选择规则一致、ids 逐位相同。
 * grid=(nq,1,1), block=(256,1,1), shared_mem=0。 */
ACE_KERNEL(ace_block_topk,
    unsigned int strata_ace_topk_ref_order_key(float s) {
        const float v = s + 0.0f;
        if (!(v == v)) return 0u;
        union { unsigned int u; float f; } cvt;
        cvt.f = v;
        const unsigned int b = cvt.u;
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    void ace_block_topk(const float* scores, const int* steps, long long max_blocks,
                        long long cap, int* ids) {
        ACE_SHARED(int, hist, 256);
        ACE_SHARED(int, s_a, 256);
        ACE_SHARED(int, s_b, 256);
        ACE_SHARED(int, s_digit, 1);
        ACE_SHARED(int, s_above, 1);
        const long long qi = BID_X;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long width = (long long)st[3];
        int* out = ids + qi * cap;
        const int t = LID_X;
        if (n_kv <= width) {
            for (long long j = t; j < n_kv; j += 256) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + 256 - 1) / 256;
        const long long b0 = (long long)t * per;
        const long long b1 = (b0 + per < nb) ? (b0 + per) : nb;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 256; i += 256) hist[i] = 0;
            BARRIER();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (long long b = b0; b < b1; ++b) {
                const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
                if (w == 0) continue;
                const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomic_add(&hist[(k >> shift) & 255], w);
            }
            BARRIER();
            if (t == 0) {
                int cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= width) break;
                    cum += hist[d];
                }
                s_digit[0] = d;
                s_above[0] = cum;
            }
            BARRIER();
            prefix |= (unsigned int)s_digit[0] << shift;
            above = s_above[0];
            BARRIER();
        }
        const unsigned int thr = prefix;
        const long long eq_budget = width - above;
        int gt = 0;
        int eq = 0;
        for (long long b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        s_a[t] = gt;
        s_b[t] = eq;
        BARRIER();
        if (t == 0) {
            int ag = 0;
            int ae = 0;
            for (int i = 0; i < 256; ++i) {
                const int g = s_a[i];
                const int e = s_b[i];
                s_a[i] = ag;
                s_b[i] = ae;
                ag += g;
                ae += e;
            }
        }
        BARRIER();
        const long long eq_before = s_b[t];
        long long my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int)my_eq;
        BARRIER();
        s_a[t] = sel;
        BARRIER();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < 256; ++i) {
                const int c = s_a[i];
                s_a[i] = a;
                a += c;
            }
        }
        BARRIER();
        long long wpos = s_a[t];
        long long eq_left = my_eq;
        for (long long b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                    out[wpos++] = (int)(b * 4 + c);
            }
        }
    }
)

/* block_topk_wide_kernel<false,false>（qsa_select.cu:2473）：1024 线程 radix 选 top-k。
 * 逐行镜像原生：每 warp 局部 256 桶直方图、位段 24/16/8/0 定位阈值、
 * 32-lane 前缀和与 ballot 压缩写出选中块。 */
ACE_KERNEL(ace_block_topk_wide,
    unsigned int strata_ace_topk_wide_order_key(float s) {
        const unsigned int b = strata_ace_f32_bits(s);
        return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    }
    void ace_block_topk_wide(const float* scores, const int* steps, long long max_blocks,
                             long long cap, int* ids) {
        const int TK_T = 1024;
        const int R = 4;
        ACE_SHARED(int, hist, 32 * 256);
        ACE_SHARED(int, s_gt, 32);
        ACE_SHARED(int, s_eq, 32);
        ACE_SHARED(int, s_digit, 1);
        ACE_SHARED(int, s_above, 1);
        const long long qi = BID_X;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long width = (long long)st[3];
        int* out = ids + qi * cap;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        if (n_kv <= width) {
            for (long long j = t; j < n_kv; j += TK_T) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + TK_T - 1) / TK_T;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = lane; i < 256; i += 32) hist[warp * 256 + i] = 0;
            k_syncwarp();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (long long b = t; b < nb; b += TK_T) {
                const int w = b < n_bid ? R : (int)(n_kv - n_bid * R);
                if (w == 0) continue;
                const unsigned int k = strata_ace_topk_wide_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask))
                    atomic_add(&hist[warp * 256 + ((k >> shift) & 255)], w);
            }
            BARRIER();
            if (t < 256) {
                int sum = 0;
                for (int w2 = 0; w2 < 32; ++w2) sum += hist[w2 * 256 + t];
                hist[t] = sum;
            }
            BARRIER();
            if (t == 0) {
                int cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= (int)width) break;
                    cum += hist[d];
                }
                s_digit[0] = d;
                s_above[0] = cum;
            }
            BARRIER();
            prefix |= (unsigned int)s_digit[0] << shift;
            above = s_above[0];
            BARRIER();
        }
        const unsigned int thr = prefix;
        const int eq_budget = (int)(width - above);
        const long long w0 = (long long)warp * 32 * per;
        int gt = 0;
        int eq = 0;
        for (long long b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
            const int w = b < n_bid ? R : (int)(n_kv - n_bid * R);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_wide_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        for (int o = 16; o > 0; o >>= 1) {
            gt += (int)k_shuffle_xor_w(gt, o, 32);
            eq += (int)k_shuffle_xor_w(eq, o, 32);
        }
        if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
        BARRIER();
        if (t == 0) {
            int eb = 0;
            int sb = 0;
            for (int w2 = 0; w2 < 32; ++w2) {
                const int g2 = s_gt[w2];
                const int e2 = s_eq[w2];
                int take = eq_budget - eb;
                if (take < 0) take = 0;
                if (take > e2) take = e2;
                s_gt[w2] = sb;
                s_eq[w2] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        BARRIER();
        int run_sel = s_gt[warp];
        int run_eq = s_eq[warp];
        for (long long r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
            const long long b = r0 + lane;
            const int w = b < nb ? (b < n_bid ? R : (int)(n_kv - n_bid * R)) : 0;
            const unsigned int k = w ? strata_ace_topk_wide_order_key(sc[b]) : 0u;
            const int my_gt = (w && k > thr) ? w : 0;
            const int my_eq = (w && k == thr) ? w : 0;
            int _any = ((my_gt | my_eq) != 0) ? 1 : 0;
            for (int _o = 16; _o > 0; _o >>= 1) _any |= (int)k_shuffle_xor_w(_any, _o, 32);
            if (!_any) continue;
            int pe = my_eq;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(pe, o, 32);
                if (lane >= o) pe += y;
            }
            int left = eq_budget - (run_eq + pe - my_eq);
            if (left < 0) left = 0;
            const int take = (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            int ps = my_sel;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(ps, o, 32);
                if (lane >= o) ps += y;
            }
            int* dst = out + run_sel + ps - my_sel;
            for (int c = 0; c < my_sel; ++c) dst[c] = (int)(b * R + c);
            run_eq += (int)k_shuffle_w(pe, 31, 32);
            run_sel += (int)k_shuffle_w(ps, 31, 32);
        }
    }
)

/* kv_append_q8_kernel<false/true>（kv_q8.cu:164）：--kv int8 生产路径的 KV 追加量化。
 * 一线程一个 64 值组的元素（block=64，grid=(kv_heads, head_dim/64, 2*N)），
 * 组内 warp XOR 归约 2 次 + shared 合并求 amax，软件 RNE f32→f16 存 scale，
 * 再按存储 scale 反解与 RNE 取整到 int8 ±127，写 VRAM 页与宿主镜像。
 * MULTI=false 与 MULTI=true 的差异只在 j=BID_Z>>1 与 stride，运行期直通可共用一核。
 * 14 参原生 ABI（含 64B KvHostPools 按值）经适配器展平为单个按值结构参数。 */
ace_kernel_t strata_ace_get_native_down_multi_tq(void) { return _ace_get_ace_native_down_multi_tq(); }
ace_kernel_t strata_ace_get_i8_put_record(void) { return _ace_get_ace_i8_put_record(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void) { return _ace_get_ace_bf16_mmvf_multi256_nt2(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt3(void) { return _ace_get_ace_bf16_mmvf_multi256_nt3(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt4(void) { return _ace_get_ace_bf16_mmvf_multi256_nt4(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt5(void) { return _ace_get_ace_bf16_mmvf_multi256_nt5(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt6(void) { return _ace_get_ace_bf16_mmvf_multi256_nt6(); }
ace_kernel_t strata_ace_get_block_scores(void) { return _ace_get_ace_block_scores(); }
ace_kernel_t strata_ace_get_block_scores_multi(void) { return _ace_get_ace_block_scores_multi(); }
ace_kernel_t strata_ace_get_block_topk_reg33(void) { return _ace_get_ace_block_topk_reg33(); }
ace_kernel_t strata_ace_get_block_topk(void) { return _ace_get_ace_block_topk(); }
ace_kernel_t strata_ace_get_block_topk_wide(void) { return _ace_get_ace_block_topk_wide(); }
