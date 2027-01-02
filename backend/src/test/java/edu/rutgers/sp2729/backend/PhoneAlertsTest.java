package edu.rutgers.sp2729.backend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** Uses a small fake ntfy server on this computer, so no real alert is ever sent. */
class PhoneAlertsTest {
    private static final DetectionEvent EVENT = new DetectionEvent(7L, "camera-01",
            Instant.parse("2027-01-15T07:14:07Z"), "coyote", 0.91, true, "cGhvdG8=", "Coyote detected.");

    private final List<String> received = Collections.synchronizedList(new ArrayList<>());
    private final List<Integer> replies = Collections.synchronizedList(new ArrayList<>());
    private HttpServer ntfy;

    @BeforeEach
    void start() throws Exception {
        ntfy = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        ntfy.createContext("/", exchange -> {
            received.add(new String(exchange.getRequestBody().readAllBytes()));
            exchange.sendResponseHeaders(replies.isEmpty() ? 200 : replies.remove(0), -1);
            exchange.close();
        });
        ntfy.start();
    }

    @AfterEach
    void stop() {
        ntfy.stop(0);
    }

    private boolean send(String topic) throws Exception {
        String url = "http://localhost:" + ntfy.getAddress().getPort();
        return new PhoneAlerts(url, topic, Duration.ofMillis(5)).send(EVENT).get(20, TimeUnit.SECONDS);
    }

    @Test
    void sendsTheDescriptionButNotThePhoto() throws Exception {
        assertTrue(send("my-topic"));
        JsonNode alert = new ObjectMapper().readTree(received.get(0));
        assertEquals("my-topic", alert.get("topic").asText());
        assertEquals("COYOTE at camera-01", alert.get("title").asText());
        assertEquals("Coyote detected.", alert.get("message").asText());
        assertFalse(received.get(0).contains("cGhvdG8="));
    }

    @Test
    void sendsNothingWithoutATopic() throws Exception {
        assertFalse(send(" "));
        assertEquals(0, received.size());
    }

    @Test
    void triesAgainWhenTheServerIsBusy() throws Exception {
        replies.addAll(List.of(503, 429));
        assertTrue(send("my-topic"));
        assertEquals(3, received.size());
    }

    @Test
    void givesUpOnARejectedAlertAndAfterFourAttempts() throws Exception {
        replies.add(400);
        assertFalse(send("my-topic"));
        assertEquals(1, received.size());
        replies.addAll(List.of(500, 500, 500, 500));
        assertFalse(send("my-topic"));
        assertEquals(5, received.size());
    }
}
