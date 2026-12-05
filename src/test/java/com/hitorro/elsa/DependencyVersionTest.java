package com.hitorro.elsa;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/** Guards against known-vulnerable dependency versions (ELSA-1). */
class DependencyVersionTest {

    private static int[] resolvedVersion(Class<?> marker, String artifactId) throws Exception {
        // Version taken from the jar file name (artifactId-X.Y.Z.jar) the class was loaded from.
        String file = java.nio.file.Path.of(marker.getProtectionDomain().getCodeSource().getLocation().toURI())
                .getFileName().toString();
        Matcher m = Pattern.compile("^" + Pattern.quote(artifactId) + "-(\\d+)\\.(\\d+)\\.(\\d+)").matcher(file);
        assertThat(m.find()).as("jar name %s matches %s-X.Y.Z", file, artifactId).isTrue();
        return new int[] {Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3))};
    }

    private static void assertAtLeast(Class<?> c, String a, int... min) throws Exception {
        int[] v = resolvedVersion(c, a);
        boolean ok = true;
        for (int i = 0; i < 3; i++) {
            if (v[i] != min[i]) { ok = v[i] > min[i]; break; }
        }
        assertThat(ok).as("%s resolved %d.%d.%d, need >= %d.%d.%d", a, v[0], v[1], v[2], min[0], min[1], min[2]).isTrue();
    }

    @Test
    void djlApi_isPatched() throws Exception {
        assertAtLeast(ai.djl.Device.class, "api", 0, 31, 1);
    }

    @Test
    void opennlpTools_isPatched() throws Exception {
        assertAtLeast(opennlp.tools.sentdetect.SentenceDetectorME.class, "opennlp-tools", 2, 5, 9);
    }

    @Test
    void assertjCore_isPatched() throws Exception {
        assertAtLeast(org.assertj.core.api.Assertions.class, "assertj-core", 3, 27, 7);
    }
}
