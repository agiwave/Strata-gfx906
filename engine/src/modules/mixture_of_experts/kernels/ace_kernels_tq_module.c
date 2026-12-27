/* 由 ace_kernels_tq.c 按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>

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

ace_kernel_t strata_ace_get_native_down_multi_tq(void) { return _ace_get_ace_native_down_multi_tq(); }

ace_kernel_t strata_ace_get_i8_put_record(void) { return _ace_get_ace_i8_put_record(); }

