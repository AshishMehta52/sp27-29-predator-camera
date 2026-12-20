package edu.rutgers.sp2729.backend;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;
import org.springframework.stereotype.Component;

/**
 * Keeps events in memory for now. Events are lost when the server restarts;
 * swap this for a database once the API is settled.
 */
@Component
public class EventStore {
    private final List<DetectionEvent> events = new CopyOnWriteArrayList<>();
    private final AtomicLong nextId = new AtomicLong(1);

    public DetectionEvent save(DetectionEvent incoming, String description) {
        DetectionEvent stored = incoming.withIdAndDescription(nextId.getAndIncrement(), description);
        events.add(stored);
        return stored;
    }

    public List<DetectionEvent> newestFirst() {
        List<DetectionEvent> copy = new ArrayList<>(events);
        copy.sort(Comparator.comparing(DetectionEvent::timestamp).reversed());
        return copy;
    }
}
