package edu.rutgers.sp2729.backend;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse.BodyHandlers;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

/**
 * Sends each event to the farmer's phone through ntfy (https://ntfy.sh), a free notification app.
 *
 * The phone subscribes to a "topic", and anyone who knows its name can read it, so the name is a
 * secret: it lives in backend/local.properties, which git ignores. Without a topic, alerts are off.
 * Only the text is sent, never the photo. Sending happens in the background, so a slow or missing
 * internet connection never delays the camera or loses the event.
 */
@Service
public class PhoneAlerts {
    private static final Logger log = LoggerFactory.getLogger(PhoneAlerts.class);
    private static final int ATTEMPTS = 4;

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    private final ObjectMapper json = new ObjectMapper();
    private final URI server;
    private final String topic;
    private final Duration retryAfter;

    @Autowired
    public PhoneAlerts(@Value("${alerts.ntfy.url}") String url, @Value("${alerts.ntfy.topic}") String topic) {
        this(url, topic, Duration.ofSeconds(15));
    }

    PhoneAlerts(String url, String topic, Duration retryAfter) {
        this.server = URI.create(url);
        this.topic = topic.strip();
        this.retryAfter = retryAfter;
        log.info("Phone alerts are {}", this.topic.isEmpty() ? "off: set alerts.ntfy.topic to turn them on" : "on");
    }

    /** Returns at once. The result, used by the tests, says whether ntfy accepted the alert. */
    public CompletableFuture<Boolean> send(DetectionEvent event) {
        if (topic.isEmpty()) {
            return CompletableFuture.completedFuture(false);
        }
        try {
            String body = json.writeValueAsString(Map.of(
                    "topic", topic,
                    "title", event.label().toUpperCase() + " at " + event.deviceId(),
                    "message", event.description(),
                    "priority", 4,  // high: makes a sound and pops up
                    "tags", List.of("warning")));
            HttpRequest request = HttpRequest.newBuilder(server).timeout(Duration.ofSeconds(10))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build();
            return attempt(request, event.id(), 1);
        } catch (JsonProcessingException e) {
            log.warn("Could not write the phone alert for event {}", event.id(), e);
            return CompletableFuture.completedFuture(false);
        }
    }

    private CompletableFuture<Boolean> attempt(HttpRequest request, Long id, int number) {
        long started = System.nanoTime();
        return http.sendAsync(request, BodyHandlers.discarding())
                .handle((reply, error) -> error == null ? reply.statusCode() : 0)  // 0: no connection
                .thenCompose(status -> {
                    if (status >= 200 && status < 300) {
                        log.info("Phone alert for event {} sent in {} ms", id, (System.nanoTime() - started) / 1_000_000);
                        return CompletableFuture.completedFuture(true);
                    }
                    boolean worthRetrying = status == 0 || status == 429 || status >= 500;
                    if (!worthRetrying || number == ATTEMPTS) {
                        log.warn("Phone alert for event {} failed after {} attempt(s), last status {}", id, number, status);
                        return CompletableFuture.completedFuture(false);
                    }
                    var later = CompletableFuture.delayedExecutor(
                            retryAfter.toMillis() * number, TimeUnit.MILLISECONDS);
                    return CompletableFuture.supplyAsync(() -> attempt(request, id, number + 1), later)
                            .thenCompose(result -> result);
                });
    }
}
